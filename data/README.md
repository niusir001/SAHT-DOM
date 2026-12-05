# Dataset Links & Preparation Guide

This repository contains **only the SAHT-DOM algorithm architecture, signal-processing operators, and evaluation code**. No raw datasets are redistributed in this repository. All public benchmark datasets can be obtained directly from their official hosts below.

## 1. Fault Diagnosis Benchmarks

| Benchmark | Sampling Rate & Modalities | Official Public Source |
| :--- | :--- | :--- |
| **CWRU Bearing Data** | 12.0 kHz · 3 accelerometers (DE, FE, BA) · 4 load levels (0–3 HP) | https://engineering.case.edu/bearingdatacenter |
| **Paderborn University (KAT) Bearing DataSet** | 64.0 kHz · 1 accelerometer + 2 stator phase currents · 32 bearings · 4 operating conditions | https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter |

## 2. Run-to-Failure Prognostic (RUL) Benchmarks

| Benchmark | Sampling Rate & Modalities | Official Public Source |
| :--- | :--- | :--- |
| **XJTU-SY Bearing Datasets** | 25.6 kHz · 2 orthogonal accelerometers · 15 RTF bearings · 3 operating conditions | https://biaowang.tech/xjtu-sy-bearing-datasets/ |
| **LDM-UPB Multi-Modal Bearing Dataset** | 64–128 kHz · Front/Rear vibration + housing temperature & load · 15 confirmed RTF bearings | https://zenodo.org/ (Paderborn University LDM Run-to-Failure Bearing Benchmark) |
| **IEEE PHM 2012 PRONOSTIA** *(Supplementary Reference)* | 25.6 kHz · 2 orthogonal accelerometers · 17 RTF bearings (Official 4/2/11 split) | https://www.femto-st.fr/en/Department-of-applied-mechanics/AS2M/Research-groups/PHM/IEEE-PHM-2012-Data-challenge |

## 3. De-Identified Industrial Validation Benchmarks

- **Industrial 3-Channel Constant-Speed Bearing Dataset (15 RTF bearings, 3 speed tiers)** and **Industrial 3-Modality Milling-Cutter Wear Dataset (11 RTF cutters: spindle vibration, cutting force, and acoustic emission)** were acquired on partner industrial testbeds and are subject to industrial confidentiality agreements.
- Both industrial datasets follow the exact same multi-channel windowed numpy/HDF5 schema expected by `saht_dom.operators` (`F_base`, `F_env`, `R`, `P`, `EV`, `t_min`) so users can run identical cross-rig and cross-equipment evaluations on any custom multi-sensor run-to-failure dataset.
