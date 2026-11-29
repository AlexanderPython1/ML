import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from scapy.all import sniff, IP, TCP, UDP
import os
import collections
from multiprocessing import Process
import random
import time
import csv
import json
import ipaddress

from pathlib import Path
from cryptography.fernet import Fernet, InvalidToken


BLACKLIST_FILE = Path(__file__).with_name("blackwall.blacklist.enc")
KEY_FILE = Path(__file__).with_name("blackwall.key")


def _cipher():
    if not KEY_FILE.exists():
        KEY_FILE.write_bytes(Fernet.generate_key())
        try:
            os.chmod(KEY_FILE, 0o600)
        except OSError:
            pass
    return Fernet(KEY_FILE.read_bytes())


def load_blacklist():
    if not BLACKLIST_FILE.exists():
        return set()
    try:
        values = json.loads(_cipher().decrypt(BLACKLIST_FILE.read_bytes()))
        return {(str(ip), int(port)) for ip, port in values}
    except (InvalidToken, ValueError, TypeError, json.JSONDecodeError):
        print("[!] Encrypted blacklist could not be read; ignoring it.")
        return set()


def save_blacklist(entries):
    payload = json.dumps(sorted(entries)).encode("utf-8")
    BLACKLIST_FILE.write_bytes(_cipher().encrypt(payload))


blacklist = load_blacklist()
# 1. Настройка GPU 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Используется устройство: {device}")

# 2. Архитектура нейросети 
class FirewallBrain(nn.Module):
    def __init__(self, input_dim):
        super(FirewallBrain, self).__init__()
        # Сжатие признаков 
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )
        # Восстановление признаков 
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
            nn.Sigmoid() 
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


INPUT_DIM = 6 
model = FirewallBrain(INPUT_DIM).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Данные для обучения
history_buffer = collections.deque(maxlen=10000)
THRESHOLD = 0.05 # Порог аномалии 

# Вспомогательная функция нормализации
def normalize(val, max_val):
    return val / max_val if max_val > 0 else 0

#  Преобразование сетевого пакета в тензор
def packet_to_features(pkt):
    if not pkt.haslayer(IP):
        return None
    
    ip_layer = pkt[IP]
    ip_src_hash = hash(ip_layer.src) % 100000 / 100000.0
    ip_dst_hash = hash(ip_layer.dst) % 100000 / 100000.0
    
    proto = 0
    sport = 0
    dport = 0
    tcp_flags = 0
    
    if pkt.haslayer(TCP):
        proto = 1.0 # TCP
        sport = normalize(pkt[TCP].sport, 65535)
        dport = normalize(pkt[TCP].dport, 65535)
        tcp_flags = normalize(int(pkt[TCP].flags), 255) # Флаги 
    elif pkt.haslayer(UDP):
        proto = 0.5 # UDP
        sport = normalize(pkt[UDP].sport, 65535)
        dport = normalize(pkt[UDP].dport, 65535)

    return [ip_src_hash, ip_dst_hash, sport, dport, proto, tcp_flags]

#  Блокировка враждебных запросов 
def block_ip(ip_address, tcp_port):
    """Record an AI-flagged TCP source in the encrypted defensive blacklist."""
    try:
        normalized_ip = str(ipaddress.ip_address(ip_address))
        port = int(tcp_port)
        if not 1 <= port <= 65535:
            return
    except (ValueError, TypeError):
        return
    entry = (normalized_ip, port)
    if entry not in blacklist:
        blacklist.add(entry)
        save_blacklist(blacklist)
        print(f"[!] Added suspicious TCP source {normalized_ip}, destination port {port} to encrypted blacklist")

#  Обработчик пакетов в реальном времени
def packet_callback(pkt):
    global THRESHOLD
    features = packet_to_features(pkt)
    if features is None:
        return

    # Конвертируем в тензор CUDA
    features_tensor = torch.tensor([features], dtype=torch.float32).to(device)
    
    # Режим инференса 
    model.eval()
    with torch.no_grad():
        reconstruction = model(features_tensor)
        loss = criterion(reconstruction, features_tensor).item()

    # Если ошибка восстановления велика — это аномалия 
    if loss > THRESHOLD and len(history_buffer) > 100:
        print(f"[WARN] Аномальный запрос! Loss: {loss:.4f} | {pkt[IP].src}:{pkt.sport if pkt.haslayer(TCP) else ''} -> {pkt[IP].dst}:{pkt.dport if pkt.haslayer(TCP) else ''}")
        if pkt.haslayer(TCP):
            block_ip(pkt[IP].src, pkt[TCP].dport)
    else:
        # Самообучение на легитимном  трафике
        history_buffer.append(features)
        if len(history_buffer) >= 32: # Накапливаем мини-батч
            model.train()
            # Берем случайный батч из истории
            batch_indices = np.random.choice(len(history_buffer), 32, replace=False)
            batch = [history_buffer[i] for i in batch_indices]
            batch_tensor = torch.tensor(batch, dtype=torch.float32).to(device)
            
            # Шаг оптимизации
            optimizer.zero_grad()
            outputs = model(batch_tensor)
            loss_train = criterion(outputs, batch_tensor)
            loss_train.backward()
            optimizer.step()

# Запуск сниффера; anomalous TCP traffic is recorded, not counterattacked.
print("[*] Defensive monitor started. Listening for traffic...")
sniff(prn=packet_callback, store=0)
        

    
