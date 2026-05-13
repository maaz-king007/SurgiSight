# 🏥 MedHack: Real-Time Surgical Video Analysis

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-yellow)
![Status](https://img.shields.io/badge/Status-Hackathon_Submission-success)

> **A computer vision pipeline for processing, analyzing, and performing real-time inference on surgical video footage using YOLO-based object detection and segmentation.**

## 📖 Overview

Briefly describe the core problem your hackathon project solves. For example: *This project was developed for [Hackathon Name] to assist medical professionals by automatically tracking instruments during surgery. It utilizes a custom-trained YOLOv8/v11 model to perform high-speed inference on surgical video streams, extracting key frames for further medical analysis.*

## ✨ Key Features

* **Real-Time Inference:** Live tracking and segmentation of medical tools using `live_inference.py`.
* **Automated Frame Extraction:** Quickly process large `.mp4` surgical videos into image datasets using `extract_frames.py` and `frame_analyzer.py`.
* **Custom YOLO Training Pipeline:** End-to-end scripts (`train_yolo.py`, `dataset.py`) for formatting data and fine-tuning Ultralytics models.
* **High Accuracy Segmentation:** Leverages state-of-the-art YOLOv8n-seg architecture for precise pixel-level masking.

---

## 📁 Repository Structure

| File/Directory | Description |
| :--- | :--- |
| `train_yolo.py` / `train.py` | Scripts for training the YOLO detection and segmentation models. |
| `inference.py` / `inference_yolo.py` | Runs the trained model on static video files and outputs labeled results. |
| `live_inference.py` | Handles real-time video stream analysis. |
| `frame_analyzer.py` | Tool for analyzing specific surgical frames for anomalies or tool presence. |
| `extract_frames.py` | Utility to slice `.mp4` video files into individual frames for training. |
| `dataset.py` / `data.yaml` | Dataset preparation scripts and configuration mapping for YOLO classes. |
| `convert_to_yolo.py` | Converts custom bounding box/polygon annotations into YOLO TXT format. |

---

## 🚀 Setup & Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/yash-m-cpu/medhack.git](https://github.com/yash-m-cpu/medhack.git)
cd medhack
