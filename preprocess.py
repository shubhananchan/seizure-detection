# from glob import glob
# import os
# import numpy as np
# import pandas as pd
# import mne
# from multiprocessing import Pool, cpu_count, freeze_support
# import datetime

# root = r'D:\szr_data\eeg_data_szr_train'

# edf_file_paths = []

# for root, dirs, files in os.walk(root):
#     for file in files:
#         if file.lower().endswith('edf'):
#             edf_file_paths.append(os.path.join(root, file))

# all_channels_le = [
#     'EEG FP1-LE', 'EEG F7-LE', 'EEG T3-LE', 'EEG T5-LE', 'EEG O1-LE',
#     'EEG FP2-LE', 'EEG F8-LE', 'EEG T4-LE', 'EEG T6-LE', 'EEG O2-LE',
#     'EEG A1-LE', 'EEG C3-LE', 'EEG CZ-LE', 'EEG C4-LE', 'EEG A2-LE',
#     'EEG F3-LE', 'EEG P3-LE', 'EEG F4-LE', 'EEG P4-LE', 'EEG EKG-LE'
# ]

# all_channels_ref = [
#     'EEG FP1-REF', 'EEG F7-REF', 'EEG T3-REF', 'EEG T5-REF', 'EEG O1-REF',
#     'EEG FP2-REF', 'EEG F8-REF', 'EEG T4-REF', 'EEG T6-REF', 'EEG O2-REF',
#     'EEG A1-REF', 'EEG C3-REF', 'EEG CZ-REF', 'EEG C4-REF', 'EEG A2-REF',
#     'EEG F3-REF', 'EEG P3-REF', 'EEG F4-REF', 'EEG P4-REF', 'EEG EKG-REF'
# ]

# def read_edf_data(file_path, start_time, stop_time, channels):
#     data = mne.io.read_raw_edf(file_path, preload=True)
#     data.set_eeg_reference()
#     data.filter(l_freq=0.5, h_freq=45) #filtering to remove artifacts
    
#     existing_channels = [ch for ch in channels if ch in data.ch_names]
#     if not existing_channels:
#         raise ValueError(f"None of the channels {channels} found in {file_path}")
    
#     data.pick_channels(existing_channels)
    
#     start_sample = int(start_time * data.info['sfreq'])
#     stop_sample = int(stop_time * data.info['sfreq'])
#     data_segment = data[:, start_sample:stop_sample][0]
    
#     if not isinstance(data_segment, np.ndarray):
#         data_segment = np.array(data_segment)
    
#     return data_segment

# def read_csv_data(csv_path):
#     return pd.read_csv(csv_path, comment='#')

# def check_channel_type(data):
#     for ch in data.ch_names:
#         if 'LE' in ch:
#             return 'LE'
#         if 'REF' in ch:
#             return 'REF'
#     raise ValueError("No 'LE' or 'REF' channels found in the data.")

# def process_file(edf_path, labels_of_interest):
#     base_name = os.path.splitext(edf_path)[0]
#     csv_path = base_name + ".csv"
    
#     if not os.path.exists(csv_path):
#         return []
    
#     csv_data = read_csv_data(csv_path)
#     csv_data = csv_data[csv_data['label'].isin(labels_of_interest)]
    
#     raw_data = mne.io.read_raw_edf(edf_path, preload=True)
#     channel_type = check_channel_type(raw_data)
    
#     if channel_type == 'LE':
#         all_channels = all_channels_le
#     elif channel_type == 'REF':
#         all_channels = all_channels_ref
    
#     df_list = []
    
#     for _, row in csv_data.iterrows():
#         start_time = row['start_time']
#         stop_time = row['stop_time']
#         label = row['label']
        
#         concatenated_data = []
#         for channel in all_channels:
#             try:
#                 data_segment = read_edf_data(edf_path, start_time, stop_time, [channel])
#                 concatenated_data.append(data_segment)
#             except ValueError as e:
#                 concatenated_data.append(np.array([np.nan] * data_segment.shape[1]))  
        
#         concatenated_data = np.vstack(concatenated_data) 
#         df_row = {
#             'data': concatenated_data, 
#             'channel': channel, 
#             'start_time': start_time, 
#             'stop_time': stop_time, 
#             'class': label,
#         }
        
#         df_list.append(df_row)
    
#     return df_list

# def process_files_in_parallel(edf_file_paths, labels_of_interest):
#     with Pool(cpu_count()) as pool:
#         results = pool.starmap(process_file, [(edf_path, labels_of_interest) for edf_path in edf_file_paths])
    
#     df_list = [item for sublist in results for item in sublist] 
#     final_df = pd.DataFrame(df_list)
#     return final_df

# if __name__ == '__main__':
#     freeze_support()
    
#     labels_of_interest = ['spsz','cpsz','absz','mysz','tnsz','tcsz']
    
#     final_df = process_files_in_parallel(edf_file_paths, labels_of_interest)
    
#     final_df.drop_duplicates(subset=['data','start_time', 'stop_time', 'class'], inplace=True)
    
#     max_m = max(data.shape[1] for data in final_df['data'])
    
#     def pad_array(array, max_length):
#         padding_width = max_length - array.shape[1]
#         padded_array = np.pad(array, ((0, 0), (0, padding_width)), mode='constant')
#         return padded_array
    
#     final_df['data'] = final_df['data'].apply(lambda x: pad_array(x, max_m))
    
#     file_path = 'final_df_spsz.pkl'
#     final_df.to_pickle(file_path)
    
#     print(f'DataFrame saved as {file_path}')

# print(datetime.datetime.now())








# from glob import glob
# import os
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import mne

# from collections import Counter

# root = 'D:\szr_data\eeg_data_szr_train'

# edf_file_paths = []

# for root, dirs, files in os.walk(root):
#     for file in files:
#         if file.lower().endswith(tuple(['edf'])):
#             edf_file_paths.append(os.path.join(root, file))

# def read_csv_data(csv_path):
#     return pd.read_csv(csv_path, comment='#')

# def count_labels_in_csv_files(edf_file_paths):
#     label_counter = Counter()

#     for edf_path in edf_file_paths:
#         base_name = edf_path.split(".")[0]
#         csv_path = base_name + ".csv"
#         csv_data = read_csv_data(csv_path)
        
#         label_counter.update(csv_data['label'])
    
#     return label_counter


# label_counts = count_labels_in_csv_files(edf_file_paths)

# print("Label counts:")
# for label, count in label_counts.items():
#     print(f"{label}: {count}")



from glob import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from collections import Counter

root = 'D:\szr_data\eeg_data_szr_train'

edf_file_paths = []

for root, dirs, files in os.walk(root):
    for file in files:
        if file.lower().endswith(tuple(['edf'])):
            edf_file_paths.append(os.path.join(root, file))


def read_csv_data(csv_path):
    return pd.read_csv(csv_path, comment='#')

# Function to count labels in the CSV files associated with EDF files
def count_labels_in_csv_files(edf_file_paths):
    label_counter = Counter()

    for edf_path in edf_file_paths:
        base_name = edf_path.split(".")[0]
        csv_path = base_name + ".csv"
        if os.path.exists(csv_path):  # Check if the CSV file exists
            csv_data = read_csv_data(csv_path)
            label_counter.update(csv_data['label'])  # Count the occurrences of each label
    
    return label_counter

# Get label counts
label_counts = count_labels_in_csv_files(edf_file_paths)

# Print label counts excluding "bckg"
print("Label counts (excluding 'bckg'):")
for label, count in label_counts.items():
    if label != 'bckg':
        print(f"{label}: {count}")

# Remove "bckg" label from plotting data
label_counts.pop('bckg', None)  # Safely remove "bckg" if it exists

# Prepare data for the plot
labels = list(label_counts.keys())
counts = list(label_counts.values())

# Plotting the label counts
plt.figure(figsize=(10, 6))
plt.bar(labels, counts, color='skyblue')
plt.xlabel('Labels')
plt.ylabel('Count')
plt.title('Label Counts for Each Seizure Type Category')
plt.xticks(rotation=45, ha='right')  # Rotate label names for better readability
plt.tight_layout()
plt.show()
