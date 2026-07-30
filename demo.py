"""
Streamlit demo for Few-Shot Bearing Fault Diagnosis.
"""

import sys
from pathlib import Path

import streamlit as st
import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from data.fewshot_sampler import FewShotDataset, EpisodicSampler
from inference import FewShotInference
from utils.signal import compute_fft, compute_statistical_features, compute_spectrogram
from utils.plot import plot_waveform, plot_spectrogram, plot_embeddings

st.set_page_config(page_title="Few-Shot Bearing Fault Diagnosis", layout="wide")

st.title("Few-Shot Bearing Fault Diagnosis")
st.markdown(
    "Classify bearing faults from vibration data using **Prototypical Networks** "
    "with only 1–5 labeled examples per fault type."
)


@st.cache_resource
def load_model():
    ckpt = "experiments/saved_models/best.pt"
    if not Path(ckpt).exists():
        return None
    infer = FewShotInference(ckpt)
    # Load a small support set for demo
    windows = np.load("data/processed/windows.npy")
    labels = np.load("data/processed/labels.npy")
    with open("data/processed/label_map.yaml") as f:
        label_map = yaml.safe_load(f)
    label_names = {v: k for k, v in label_map.items()}

    dataset = FewShotDataset(windows, labels)
    sampler = EpisodicSampler(dataset, n_way=4, k_shot=5, k_query=5)
    s_x, s_y, q_x, q_y = sampler.sample_episode()
    infer.set_support_set(s_x, s_y, label_names)

    return infer, label_names, dataset


@st.cache_resource
def load_data():
    windows = np.load("data/processed/windows.npy")
    labels = np.load("data/processed/labels.npy")
    with open("data/processed/label_map.yaml") as f:
        label_map = yaml.safe_load(f)
    label_names = {v: k for k, v in label_map.items()}
    return windows, labels, label_names


st.sidebar.header("Controls")
view_mode = st.sidebar.radio("View Mode", ["Single Prediction", "Embedding Space", "Benchmark"])

result = load_model()
if result is None:
    st.warning("No trained model found. Run `python train.py` first.")
    st.stop()

infer, label_names, dataset = result
windows, labels, _ = load_data()

if view_mode == "Single Prediction":
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Select a Sample")
        num_classes = len(label_names)
        fault_type = st.selectbox("Fault Type", list(label_names.values()))
        fault_id = [k for k, v in label_names.items() if v == fault_type][0]
        sample_indices = np.where(labels == fault_id)[0]
        if len(sample_indices) == 0:
            st.error(f"No samples for {fault_type}")
            st.stop()
        sample_idx = st.slider("Sample Index", 0, len(sample_indices) - 1, 0)
        idx = sample_indices[sample_idx]

        window = torch.FloatTensor(windows[idx]).unsqueeze(0)
        true_label = label_names[int(labels[idx])]

        st.metric("True Label", true_label)

        # Plot waveform
        fig = plot_waveform(windows[idx], title=f"Vibration Signal ({true_label})")
        st.pyplot(fig)
        plt.close(fig)

        # Statistical features
        features = compute_statistical_features(windows[idx])
        st.subheader("Statistical Features")
        cols = st.columns(4)
        for i, (k, v) in enumerate(features.items()):
            cols[i % 4].metric(k, f"{v:.4f}")

    with col2:
        st.subheader("Prediction")
        if st.button("Classify", type="primary"):
            with st.spinner("Computing..."):
                result = infer.predict(window)

            pred_label = label_names.get(result["prediction"], "Unknown")
            st.metric("Prediction", pred_label)
            st.metric("Confidence", f"{result['confidence']:.2%}")

            # Probability bar chart
            prob_names = [label_names.get(i, f"Class {i}") for i in range(len(result["probabilities"]))]
            fig, ax = plt.subplots(figsize=(6, 3))
            colors = ["#2ecc71" if i == result["prediction"] else "#95a5a6" for i in range(len(result["probabilities"]))]
            ax.barh(prob_names, result["probabilities"], color=colors)
            ax.set_xlabel("Probability")
            ax.set_title("Class Probabilities")
            st.pyplot(fig)
            plt.close(fig)

            # Nearest neighbors
            if result["neighbors"]:
                st.subheader(f"Top-{len(result['neighbors'])} Nearest Support Samples")
                for n in result["neighbors"]:
                    st.caption(f"{n['label_name']} — distance: {n['distance']:.4f}")

elif view_mode == "Embedding Space":
    st.subheader("Embedding Visualization (t-SNE)")
    st.markdown("Projecting learned embeddings into 2D to visualize fault-type clustering.")

    n_samples = st.slider("Samples", 100, 2000, 500)
    if st.button("Generate Embeddings", type="primary"):
        with st.spinner("Computing embeddings..."):
            idxs = np.random.choice(len(dataset), n_samples, replace=False)
            batch_x = torch.stack([dataset[i][0] for i in idxs])
            batch_y = [int(dataset[i][1].item()) for i in idxs]

            with torch.no_grad():
                embeddings = infer.model(batch_x)

            fig = plot_embeddings(
                embeddings.cpu(),
                batch_y,
                label_names,
                title="t-SNE of Learned Embeddings",
            )
            st.pyplot(fig)
            plt.close(fig)

elif view_mode == "Benchmark":
    st.subheader("Inference Benchmark")

    if st.button("Run Benchmark", type="primary"):
        with st.spinner("Benchmarking..."):
            from benchmark import benchmark_inference, benchmark_prototype_computation

            device = torch.device("cpu")
            inf = benchmark_inference(infer.model, device, num_runs=200)
            proto = benchmark_prototype_computation(infer.model, device, num_runs=100)

            st.subheader("Single Inference")
            cols = st.columns(3)
            cols[0].metric("Avg Latency", f"{inf['avg_latency_ms']:.2f} ms")
            cols[1].metric("Throughput", f"{inf['throughput_inf_per_sec']:.0f} inf/s")
            cols[2].metric("Memory", f"{inf['memory_mb']:.1f} MB")

            st.subheader("Full Episode (5-way, 5-shot)")
            cols = st.columns(2)
            cols[0].metric("Avg Episode Latency", f"{proto['avg_episode_latency_ms']:.2f} ms")
            cols[1].metric("Episodes/sec", f"{proto['episodes_per_sec']:.1f}")