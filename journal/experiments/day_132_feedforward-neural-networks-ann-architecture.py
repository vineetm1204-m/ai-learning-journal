import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

torch.manual_seed(132)
np.random.seed(132)

class FlexibleANN(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, activation='relu', dropout_rate=0.0, use_batchnorm=False):
        super().__init__()
        self.layers = nn.ModuleList()
        self.activation_name = activation
        self.use_batchnorm = use_batchnorm
        
        activations = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'leaky_relu': nn.LeakyReLU(0.01),
            'elu': nn.ELU(),
            'gelu': nn.GELU()
        }
        self.activation = activations[activation]
        
        prev_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            self.layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batchnorm:
                self.layers.append(nn.BatchNorm1d(hidden_dim))
            self.layers.append(self.activation)
            if dropout_rate > 0:
                self.layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        self.layers.append(nn.Linear(prev_dim, output_dim))
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

def generate_data(n_samples=2000, n_features=20, n_classes=3, n_informative=10, random_state=132):
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features, n_informative=n_informative,
        n_redundant=5, n_classes=n_classes, n_clusters_per_class=1,
        class_sep=1.2, random_state=random_state
    )
    return X, y

def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=100, device='cpu'):
    model.to(device)
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == y_batch).sum().item()
            train_total += y_batch.size(0)
        
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * X_batch.size(0)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == y_batch).sum().item()
                val_total += y_batch.size(0)
        
        history['train_loss'].append(train_loss / train_total)
        history['val_loss'].append(val_loss / val_total)
        history['train_acc'].append(train_correct / train_total)
        history['val_acc'].append(val_correct / val_total)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:3d} | Train Loss: {history['train_loss'][-1]:.4f} | Val Loss: {history['val_loss'][-1]:.4f} | Train Acc: {history['train_acc'][-1]:.4f} | Val Acc: {history['val_acc'][-1]:.4f}")
    
    return history

def plot_history(histories, labels, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for history, label in zip(histories, labels):
        axes[0].plot(history['train_loss'], label=f'{label} Train', linestyle='--', alpha=0.7)
        axes[0].plot(history['val_loss'], label=f'{label} Val', alpha=0.7)
    axes[0].set_title('Loss Curves')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    for history, label in zip(histories, labels):
        axes[1].plot(history['train_acc'], label=f'{label} Train', linestyle='--', alpha=0.7)
        axes[1].plot(history['val_acc'], label=f'{label} Val', alpha=0.7)
    axes[1].set_title('Accuracy Curves')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def main():
    print("=" * 60)
    print("Day 132: Feedforward Neural Network Architecture Experiment")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    X, y = generate_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=132, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=132, stratify=y_train)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    train_dataset = torch.utils.data.TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = torch.utils.data.TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    test_dataset = torch.utils.data.TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    input_dim = X.shape[1]
    output_dim = len(np.unique(y))
    
    architectures = {
        'Shallow (1x64)': [64],
        'Deep (3x64)': [64, 64, 64],
        'Bottleneck (128-32-128)': [128, 32, 128],
        'Wide (256)': [256],
        'Pyramid (128-64-32)': [128, 64, 32],
    }
    
    histories = []
    labels = []
    models = {}
    
    for name, hidden_dims in architectures.items():
        print(f"\n{'='*60}")
        print(f"Training: {name} - Hidden dims: {hidden_dims}")
        print(f"{'='*60}")
        
        model = FlexibleANN(input_dim, hidden_dims, output_dim, activation='relu', dropout_rate=0.2, use_batchnorm=True)
        print(f"Parameters: {count_parameters(model):,}")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        
        history = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=80, device=device)
        histories.append(history)
        labels.append(name)
        models[name] = model
    
    plot_history(histories, labels, "Architecture Comparison: Loss & Accuracy")
    
    print("\n" + "=" * 60)
    print("Test Set Evaluation")
    print("=" * 60)
    
    for name, model in models.items():
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(device)
                outputs = model(X_batch)
                _, predicted = torch.max(outputs, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(y_batch.numpy())
        
        acc = accuracy_score(all_targets, all_preds)
        print(f"\n{name}: Test Accuracy = {acc:.4f}")
        print(classification_report(all_targets, all_preds, digits=4))
    
    print("\n" + "=" * 60)
    print("Activation Function Comparison (Fixed Architecture: 128-64-32)")
    print("=" * 60)
    
    activations = ['relu', 'tanh', 'sigmoid', 'leaky_relu', 'elu', 'gelu']
    act_histories = []
    act_labels = []
    
    for act in activations:
        print(f"\nTraining with {act} activation...")
        model = FlexibleANN(input_dim, [128, 64, 32], output_dim, activation=act, dropout_rate=0.1, use_batchnorm=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        history = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=60, device=device)
        act_histories.append(history)
        act_labels.append(act)
    
    plot_history(act_histories, act_labels, "Activation Function Comparison")
    
    print("\n" + "=" * 60)
    print("Regularization Ablation (Architecture: 128-64-32, ReLU)")
    print("=" * 60)
    
    reg_configs = [
        ('No Regularization', {'dropout_rate': 0.0, 'use_batchnorm': False, 'weight_decay': 0.0}),
        ('Dropout Only', {'dropout_rate': 0.3, 'use_batchnorm': False, 'weight_decay': 0.0}),
        ('BatchNorm Only', {'dropout_rate': 0.0, 'use_batchnorm': True, 'weight_decay': 0.0}),
        ('Weight Decay Only', {'dropout_rate': 0.0, 'use_batchnorm': False, 'weight_decay': 1e-3}),
        ('Full Regularization', {'dropout_rate': 0.2, 'use_batchnorm': True, 'weight_decay': 1e-4}),
    ]
    
    reg_histories = []
    reg_labels = []
    
    for name, config in reg_configs:
        print(f"\nTraining: {name}")
        model = FlexibleANN(input_dim, [128, 64, 32], output_dim, activation='relu', 
                           dropout_rate=config['dropout_rate'], use_batchnorm=config['use_batchnorm'])
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=config['weight_decay'])
        history = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=60, device=device)
        reg_histories.append(history)
        reg_labels.append(name)
    
    plot_history(reg_histories, reg_labels, "Regularization Ablation Study")
    
    print("\n" + "=" * 60)
    print("Experiment Complete - Day 132")
    print("=" * 60)

if __name__ == "__main__":
    main()