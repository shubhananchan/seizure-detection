import json

# Metadata for 10 EDF files
edf_metadata = {
    "aaaaaaac_s001_t000.edf": {
        "seizure_type": "Complex Partial Seizure",
        "seizure_intervals": [(38,183)]  # In seconds
    },
    "aaaaaaac_s002_t000.edf": {
        "seizure_type": "Generalized Seizure",
        "seizure_intervals": [(20, 30)]
    }
    # Add more entries for other EDF files...
}

with open("edf_metadata.json", "w") as f:
    json.dump(edf_metadata, f)


import h5py
import json

# Save metadata as an attribute in the H5 model file
with h5py.File("model_1.h5", "a") as f:
    f.attrs['edf_metadata'] = json.dumps(edf_metadata)
