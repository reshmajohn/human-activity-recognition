# Human Activity Recognition in Smart-Home Environments

Institute for AI Research Award Project | January 2024 - Present

## Overview

This repository contains the research and implementation work on human activity recognition (HAR) in smart-home environments using ambient sensor data. The project explores multiple deep learning architectures to classify activities of daily living (ADLs) from binary sensor streams, with a focus on achieving high accuracy without relying on wearable or camera-based sensors.

The datasets used are from the CASAS smart-home project (Washington State University), specifically the **Aruba**, **Milan**, and **Cairo** datasets, which consist of timestamped motion sensor and other ambient sensor events annotated with activity labels.

---

## Project Structure

- **data-analysis-helper** — data cleaning scripts and exploratory analysis documents
- **dataset-analysis** — thorough EDA of the Aruba and Milan datasets (notebooks in `ipynb/`, equivalent scripts in `py/`)
- **dcnn** — dual-branch CNN and DNN model experiments across Aruba, Milan, and Cairo datasets
- **deep-casas-correction** — corrected reimplementation of the Deep-CASAS model, plus t-SNE visualizations of learned feature representations
- **fcn** — fully convolutional network experiments
- **loc-and-encoding** — IndoorLoc positioning and positional encoding experiments

---

## Models and Approaches

### Deep-CASAS (Corrected Reimplementation)
The original Deep-CASAS architecture (Al-Hussaini et al.) was reproduced and corrected. Identified and fixed issues in the original published implementation relating to data preprocessing and label encoding. t-SNE visualizations (`deep-casas-correction/`) are used to inspect learned feature representations across different activity classes.

### DCNN (Dual-branch CNN / Deep CNN)
A convolutional neural network designed to process sensor activation sequences. Two input representations were explored:
- **Grayscale** sensor activation maps
- **RGB** multi-channel sensor maps

Experiments were run across the Aruba, Milan, and Cairo datasets. The `dcnn/` directory includes a general DNN baseline alongside the CNN variants.

### FCN (Fully Convolutional Network)
A fully convolutional network applied to the sensor time-series, eliminating fully connected layers to improve generalization across varying sequence lengths.

### Positional Encoding and IndoorLoc
Experiments in `loc-and-encoding/` investigate whether incorporating spatial sensor location information (via positional encoding, inspired by transformer architectures) can improve activity recognition accuracy when combined with temporal sensor data. The IndoorLoc dataset is used for positioning reference.

---

## Dataset Preprocessing

Raw CASAS dataset files require cleaning and structuring before model training. The `data-analysis-helper/` and `dataset-analysis/` directories contain notebooks and scripts that handle:

- Parsing raw sensor event logs
- Conflict resolution for overlapping activity annotations
- Activity label consolidation and filtering
- Feature engineering: sensor co-activation windows, activity transition encoding

Analysis outputs (CSV, pickle files) are generated from these notebooks and used as inputs to the model training pipelines.

---

## Key Results

- Achieved over **95% accuracy** on the Aruba dataset using the corrected Deep-CASAS model.
- CNN-based architectures (DCNN with RGB representation) outperformed the grayscale variant on multi-resident datasets.
- Positional encoding showed marginal improvements on datasets with known sensor layout information.

---

## Dependencies

The notebooks use the following primary libraries:

- Python 3.x
- TensorFlow / Keras
- NumPy, Pandas
- Scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook

---

## Dataset

The CASAS smart-home datasets are publicly available through Washington State University:  
[http://casas.wsu.edu/datasets/](http://casas.wsu.edu/datasets/)

---

## References

- Al-Hussaini et al., *Deep-CASAS: Deep Learning for Context-Aware Sensor-based Activity recognition in Smart-homes*, 2021.
- CASAS Smart Home Project, Washington State University — [http://casas.wsu.edu](http://casas.wsu.edu)
