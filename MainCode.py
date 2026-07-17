import os
import json
import pickle
import numpy as np
import pandas as pd
import psutil
import time
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Tuple
import logging
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataCollector:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

    def collect_features(self) -> Dict:
        features = {}
        try:
            connections = [c for c in psutil.net_connections(kind='inet') if c.status == 'ESTABLISHED' and c.raddr]
            features['num_connections'] = len(connections)
            external = [c for c in connections if not c.raddr.ip.startswith(('192.168.', '10.', '127.'))]
            features['num_external'] = len(external)
            features['unique_ports'] = len(set(c.raddr.port for c in connections if c.raddr and c.raddr.port > 0))

            processes = []
            for proc in psutil.process_iter(['pid', 'cpu_percent', 'memory_percent']):
                try:
                    pinfo = proc.info
                    processes.append({'cpu': pinfo['cpu_percent'] or 0, 'memory': pinfo['memory_percent'] or 0})
                except:
                    continue
            features['num_processes'] = len(processes)
            features['avg_cpu'] = np.mean([p['cpu'] for p in processes]) if processes else 0
            features['avg_memory'] = np.mean([p['memory'] for p in processes]) if processes else 0
            features['max_cpu'] = max([p['cpu'] for p in processes]) if processes else 0

            net_io = psutil.net_io_counters()
            features['bytes_sent'] = net_io.bytes_sent
            features['bytes_recv'] = net_io.bytes_recv
            features['total_bytes'] = features['bytes_sent'] + features['bytes_recv']

            features['cpu_percent'] = psutil.cpu_percent(interval=1)
            features['memory_percent'] = psutil.virtual_memory().percent
        except Exception as e:
            logger.error(f"Error collecting features: {e}")
        return features

    def collect_sample(self) -> np.ndarray:
        f = self.collect_features()
        return np.array([
            f.get('num_connections', 0), f.get('num_external', 0), f.get('unique_ports', 0),
            f.get('num_processes', 0), f.get('avg_cpu', 0), f.get('avg_memory', 0),
            f.get('max_cpu', 0), f.get('bytes_sent', 0), f.get('bytes_recv', 0),
            f.get('total_bytes', 0), f.get('cpu_percent', 0), f.get('memory_percent', 0)
        ], dtype=np.float32)

    def collect_training_data(self, duration_hours: int = 24, interval: int = 60):
        logger.info(f"Collecting data for {duration_hours} hours...")
        samples, timestamps = [], []
        end_time = time.time() + duration_hours * 3600
        while time.time() < end_time:
            samples.append(self.collect_sample())
            timestamps.append(datetime.now().isoformat())
            if len(samples) % 10 == 0:
                logger.info(f"Collected {len(samples)} samples")
            time.sleep(interval)

        df = pd.DataFrame(samples, columns=[
            'connections', 'external', 'ports', 'processes', 'avg_cpu', 'avg_memory',
            'max_cpu', 'bytes_sent', 'bytes_recv', 'total_bytes', 'cpu_percent', 'memory_percent'
        ])
        df['timestamp'] = timestamps
        filepath = self.data_dir / f'training_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        df.to_csv(filepath, index=False)
        logger.info(f"Data saved to {filepath}")
        return np.array(samples), filepath

    def load_data(self, filepath: str) -> np.ndarray:
        df = pd.read_csv(filepath)
        return df.drop('timestamp', axis=1).values if 'timestamp' in df.columns else df.values


class AnomalyAutoencoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class UEBAModel:
    def __init__(self, input_dim: int = 12):
        self.input_dim = input_dim
        self.model = None
        self.scaler = StandardScaler()
        self.threshold = None
        self.is_trained = False

    def train(self, X: np.ndarray, epochs: int = 100, batch_size: int = 32, percentile: float = 95):
        logger.info(f"Training on {len(X)} samples...")
        X_scaled = self.scaler.fit_transform(X)
        dataset = DataLoader(TensorDataset(torch.FloatTensor(X_scaled)), batch_size=batch_size, shuffle=True)

        self.model = AnomalyAutoencoder(self.input_dim)
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(epochs):
            loss_sum = 0
            for batch in dataset:
                data = batch[0]
                optimizer.zero_grad()
                loss = criterion(self.model(data), data)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item()
            if epoch % 20 == 0:
                logger.info(f"Epoch {epoch}, Loss: {loss_sum / len(dataset):.4f}")

        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled)
            errors = torch.mean((X_tensor - self.model(X_tensor)) ** 2, dim=1).numpy()
            self.threshold = np.percentile(errors, percentile)

        self.is_trained = True
        logger.info(f"Training complete. Threshold: {self.threshold:.4f}")
        return self

    def detect(self, sample: np.ndarray) -> Tuple[bool, float]:
        if not self.is_trained:
            raise ValueError("Model not trained")
        sample_scaled = self.scaler.transform(sample.reshape(1, -1))
        self.model.eval()
        with torch.no_grad():
            error = torch.mean(
                (torch.FloatTensor(sample_scaled) - self.model(torch.FloatTensor(sample_scaled))) ** 2).item()
        return error > self.threshold, error

    def save(self, filepath: str):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model_state': self.model.state_dict(),
                'scaler': self.scaler,
                'threshold': self.threshold,
                'input_dim': self.input_dim,
                'is_trained': self.is_trained
            }, f)

    def load(self, filepath: str):
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        self.input_dim = state['input_dim']
        self.threshold = state['threshold']
        self.is_trained = state['is_trained']
        self.scaler = state['scaler']
        self.model = AnomalyAutoencoder(self.input_dim)
        self.model.load_state_dict(state['model_state'])
        logger.info(f"Model loaded from {filepath}")


class UEBASystem:
    def __init__(self):
        self.data_dir = Path("data")
        self.model_dir = Path("models")
        self.data_dir.mkdir(exist_ok=True)
        self.model_dir.mkdir(exist_ok=True)
        self.collector = DataCollector()
        self.model = UEBAModel()
        self.alerts = []

    def collect_data(self, hours: int = 24):
        return self.collector.collect_training_data(hours)

    def train_model(self, X: np.ndarray):
        self.model.train(X)
        path = self.model_dir / f'model_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl'
        self.model.save(path)
        return path

    def full_pipeline(self, hours: int = 24):
        X, data_path = self.collect_data(hours)
        model_path = self.train_model(X)
        return X, data_path, model_path

    def monitor(self, duration: int = 60, interval: int = 5):
        logger.info(f"Monitoring for {duration} seconds...")
        results = []
        start = time.time()
        while time.time() - start < duration:
            features = self.collector.collect_features()
            sample = self.collector.collect_sample()
            try:
                is_anomaly, error = self.model.detect(sample)
                if is_anomaly:
                    alert = {
                        'timestamp': datetime.now().isoformat(),
                        'features': features,
                        'error': error,
                        'analysis': self.classify_anomaly(features)
                    }
                    self.alerts.append(alert)
                    results.append(alert)
                    logger.warning(f"Anomaly detected! Severity: {alert['analysis']['severity']}")
            except Exception as e:
                logger.error(f"Error: {e}")
            time.sleep(interval)
        return results

    def classify_anomaly(self, features: Dict) -> Dict:
        threats = []
        severity = "low"

        if features.get('num_external', 0) > 10:
            threats.append({'type': 'suspicious_network', 'description': 'Multiple external connections'})
            severity = "high"

        if features.get('max_cpu', 0) > 80:
            threats.append({'type': 'high_cpu', 'description': 'High CPU usage'})
            if severity != "high":
                severity = "medium"

        if features.get('total_bytes', 0) > 50000000:
            threats.append({'type': 'data_exfiltration', 'description': 'Large data transfer'})
            severity = "high"

        if features.get('unique_ports', 0) > 20:
            threats.append({'type': 'port_scanning', 'description': 'Multiple ports accessed'})
            if severity == "low":
                severity = "medium"

        return {
            'severity': severity,
            'threats': threats,
            'recommendations': self.get_recommendations(threats)
        }

    def get_recommendations(self, threats: List[Dict]) -> List[str]:
        recs = []
        types = [t['type'] for t in threats]
        if 'suspicious_network' in types:
            recs.append("Check and block suspicious connections")
        if 'high_cpu' in types:
            recs.append("Check processes for malware/mining")
        if 'data_exfiltration' in types:
            recs.append("Monitor outbound traffic")
        if 'port_scanning' in types:
            recs.append("Check for scanning tools")
        return recs or ["Run system security scan"]

    def generate_report(self, output: str = "reports/report.json"):
        report = {
            'timestamp': datetime.now().isoformat(),
            'total': len(self.alerts),
            'alerts': self.alerts
        }
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, 'w') as f:
            json.dump(report, f, indent=2)
        return report