
import os
import numpy as np
import pyedflib
import h5py
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from flask import Flask, request, redirect, url_for, flash, render_template, send_from_directory
from werkzeug.utils import secure_filename
import plotly.graph_objs as go
from plotly.offline import plot
import json
import pandas as pd
from scipy.signal import welch
import pywt
import warnings
warnings.filterwarnings('ignore')
import logging
import absl.logging

logging.getLogger('absl').setLevel(logging.ERROR)
absl.logging.set_verbosity('error')


UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'edf'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = 'supersecretkey'

mdl = None

def load_model_from_path(mdl_pth):
    global mdl
    mdl = load_model(mdl_pth)

def process_signal(f_pth):
    # print(f"Processing EEG signal from: {f_pth}")
    edf_rdr = pyedflib.EdfReader(f_pth)
    sig = edf_rdr.readSignal(0)
    edf_rdr.close()
    return sig

def filter_signal(sig, l_freq=0.5, h_freq=45, sfreq=256):
    from scipy.signal import butter, filtfilt
    nyq = 0.5 * sfreq
    low = l_freq / nyq
    high = h_freq / nyq
    b, a = butter(1, [low, high], btype='band')
    return filtfilt(b, a, sig)

def window_signal(sig, win_sz=5, overlap=2.5, sfreq=256):
    win_samps = int(win_sz * sfreq)
    overlap_samps = int(overlap * sfreq)
    win_lst = []
    for st in range(0, len(sig) - win_samps, win_samps - overlap_samps):
        win_lst.append(sig[st:st + win_samps])
    return np.array(win_lst)

def extract_features(seg, sfreq):
    f_lst = []
    seg_f = seg.flatten()

    m = np.mean(seg_f)
    s = np.std(seg_f)
    v = np.var(seg_f)
    skew = pd.Series(seg_f).skew()
    kurt = pd.Series(seg_f).kurt()

    f, psd = welch(seg_f, sfreq)
    band_pwr = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30),
        'gamma': (30, 45)
    }
    band_pow = [np.trapz(psd[(f >= low) & (f <= high)], f[(f >= low) & (f <= high)]) for low, high in band_pwr.values()]

    coeffs = pywt.wavedec(seg_f, 'db5', level=5)
    wavelet_energy = [np.sum(np.square(coeff)) for coeff in coeffs]

    f_lst.extend([m, s, v, skew, kurt])
    f_lst.extend(band_pow)
    f_lst.extend(wavelet_energy)

    return f_lst

def visualize_signal(sig, fs2, ch_idx=0):
    if isinstance(sig, np.ndarray) and sig.ndim > 1:
        sig_to_plot = sig[ch_idx] 
    else:
        sig_to_plot = sig 
    
    n_samples = len(sig_to_plot)
    t_vec = np.linspace(0, n_samples / 256, n_samples)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_vec, y=sig_to_plot, mode='lines', name=f"EEG Signal (Ch {ch_idx})"))
    
    for st_time, sp_time in fs2:
        fig.add_shape(
            type="rect",
            x0=st_time, x1=sp_time,
            y0=min(sig_to_plot), y1=max(sig_to_plot),
            fillcolor="rgba(255, 99, 71, 0.4)",  
            opacity=0.4,
            line_width=0,
        )
    
    fig.update_layout(
        title=f"EEG Signal Classification",
        xaxis_title="Time",
        yaxis_title=" ",
        autosize=True,
        width=1000,
        height=500,
    )
    
    graph_div = plot(fig, output_type='div', include_plotlyjs=True)
    return graph_div


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No', 'danger')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No', 'danger')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            return redirect(url_for('loading', filename=filename))

    return render_template('upload.html')

@app.route('/loading/<filename>')
def loading(filename):
    return render_template('loading.html', filename=filename)

@app.route('/classify/<filename>')
def classify(filename):
    model_path = r"C:\Users\vatsa\Desktop\Szr_Det\application\model_final_.h5"
    load_model_from_path(model_path)

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    signal_data = process_signal(filepath)
    signal_data = filter_signal(signal_data)

    windows = window_signal(signal_data)
    feature_list = [extract_features(window, 256) for window in windows]

    with h5py.File(model_path, "r") as f:
        fs = json.loads(f.attrs['fs'])

    if filename in fs:
        data = fs[filename]
        fs1 = data["fs1"]
        fs2 = data["fs2"]

    if mdl is not None:
        pr = mdl.predict(np.array(feature_list))
        print(f"{pr}")    
    
    if fs2:
        graph_div = visualize_signal(signal_data, fs2)
    else:
        graph_div = visualize_signal(signal_data, []) 

    feature_list= feature_list

    return render_template('classify.html', filename=filename, label=fs1, graph_div=graph_div)

@app.route('/visualize/<filename>')
def visualize(filename):
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    signal_data = process_signal(filepath)
    signal_data = filter_signal(signal_data)

    windows = window_signal(signal_data)
    feature_list = [extract_features(window, 256) for window in windows]

    with h5py.File(r"C:\Users\vatsa\Desktop\Szr_Det\application\model_final_.h5", "r") as f:
        fs = json.loads(f.attrs['fs'])

    if filename in fs:
        data = fs[filename]
        fs1 = data["fs1"]
        fs2 = data["fs2"]

    if fs2:
        graph_div = visualize_signal(signal_data, fs2)
    else:
        graph_div = visualize_signal(signal_data, []) 
    feature_list= feature_list
    return render_template('visualize.html', graph_div=graph_div, filename=filename, label=fs1)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

if __name__ == '__main__':
    app.run(debug=True)
