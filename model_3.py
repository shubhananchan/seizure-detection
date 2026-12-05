import os
import mne
import pandas as pd
import numpy as np
import pickle
from scipy.signal import welch
import pywt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LSTM, TimeDistributed
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

def load_and_filter_data(edf_path, csv_path, l_freq=0.5, h_freq=45):
    raw = mne.io.read_raw_edf(edf_path, preload=True)
    raw.filter(l_freq=l_freq, h_freq=h_freq)
    data = raw.get_data()
    df = pd.read_csv(csv_path, skiprows=5)
    return data, df, raw.info['sfreq']

def extract_features(segment, sfreq):
    features = []
    segment_flat = segment.flatten()

    mean = np.mean(segment_flat) #time-domain
    std = np.std(segment_flat)
    var = np.var(segment_flat)
    skewness = pd.Series(segment_flat).skew()
    kurtosis = pd.Series(segment_flat).kurt()

    f, psd = welch(segment_flat, sfreq) #frequency domain
    power_bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}
    band_power = [np.trapz(psd[(f >= low) & (f <= high)], f[(f >= low) & (f <= high)]) for low, high in power_bands.values()]

    coeffs = pywt.wavedec(segment_flat, 'db4', level=5) #wavelet
    wavelet_energy = [np.sum(np.square(coeff)) for coeff in coeffs]

    features.extend([mean, std, var, skewness, kurtosis])
    features.extend(band_power)
    features.extend(wavelet_energy)

    return features

def preprocess_data(data, df, selected_labels, sfreq):
    df_filtered = df[df['label'].isin(selected_labels)]
    segments, labels = [], []
    for _, row in df_filtered.iterrows():
        start = int(row['start_time'] * sfreq)
        stop = int(row['stop_time'] * sfreq)
        segment = data[:, start:stop]
        features = extract_features(segment, sfreq)
        segments.append(features)
        labels.append(row['label'])
    return segments, labels

def process_directory(base_path, selected_labels, l_freq=0.5, h_freq=45):
    all_segments, all_labels = [], []
    for root, _, files in os.walk(base_path):
        for file in files:
            if file.endswith('.edf'):
                edf_path = os.path.join(root, file)
                csv_path = edf_path.replace('.edf', '.csv')
                if os.path.exists(csv_path):
                    data, df, sfreq = load_and_filter_data(edf_path, csv_path, l_freq, h_freq)
                    segments, labels = preprocess_data(data, df, selected_labels, sfreq)
                    all_segments.extend(segments)
                    all_labels.extend(labels)
    return all_segments, all_labels

base_path = 'D:\\szr_data\\eeg_data_szr_train'
selected_labels = ['bckg','gnsz', 'fnsz','cpsz', 'spsz', 'tcsz', 'mysz', 'tnsz', 'absz','cnsz','atsz']

preprocessed_data_path = r'D:\saved_models1\preprocessed_data.pkl'

if os.path.exists(preprocessed_data_path):
    print("Loading preprocessed data")
    with open(preprocessed_data_path, 'rb') as f:
        all_segments, all_labels = pickle.load(f)
else:
    print("Processing and saving data")

    all_segments, all_labels = process_directory(base_path, selected_labels)
    
    with open(preprocessed_data_path, 'wb') as f:
        pickle.dump((all_segments, all_labels), f)

if len(all_segments) == 0:
    raise ValueError("No valid segments found. Please check the data and labels.")

le = LabelEncoder()
labels_encoded = le.fit_transform(all_labels)

scaler = StandardScaler()
all_segments = scaler.fit_transform(all_segments)

X = np.array(all_segments).reshape(-1, 1, len(all_segments[0]))

X_train, X_test, y_train, y_test = train_test_split(X, labels_encoded, test_size=0.2, random_state=42)
print(X_train)
print(y_train)


def create_model(input_shape, num_classes):
    model = Sequential()
    model.add(LSTM(128, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.5))
    model.add(LSTM(64, return_sequences=False))
    model.add(Dropout(0.5))
    model.add(Dense(128, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    model.add(Dense(64, activation = 'relu'))
    model.add(Dropout(0.5))
    model.add(Dense(32, activation = 'relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    print('num classes',num_classes)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cvscores = []

model_dir = r"D:\saved_models1"
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

for fold, (train, val) in enumerate(kfold.split(X_train, y_train)):
    model = create_model((X_train.shape[1], X_train.shape[2]), len(selected_labels))
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model_checkpoint = ModelCheckpoint(os.path.join(model_dir, f'model_fold_{fold + 1}.h5'), save_best_only=True, monitor='val_loss')
    model.fit(X_train[train], y_train[train], epochs=50, batch_size=64, validation_data=(X_train[val], y_train[val]), callbacks=[early_stopping, model_checkpoint])
    scores = model.evaluate(X_train[val], y_train[val], verbose=0)
    print(f"{model.metrics_names[1]}: {scores[1] * 100:.2f}%")
    cvscores.append(scores[1] * 100)

print(f"mean accuracy: {np.mean(cvscores):.2f}%")

model.save(r'D:\saved_models1\final_model.h5')

