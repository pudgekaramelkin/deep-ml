# --- cell 1 ---
import torch
import torch.nn as nn
import torch.optim as optim
from copy import deepcopy

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    history = []
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    samples_train_size = X_train.size(0)
    samples_val_size = X_val.size(0)

    best_accuracy = -1.0
    best_val_loss = float("inf")
    best_weights = deepcopy(model.state_dict())

    patience = 10
    bad_epochs = 0

    for epoch in range(epochs):
        model.train()

        idx = torch.randperm(samples_train_size)
        X_train_shuffle, y_train_shuffle = X_train[idx], y_train[idx]

        train_loss = 0.0

        for i in range(0, samples_train_size, batch_size):
            optimizer.zero_grad()

            X_batch = X_train_shuffle[i:i + batch_size]
            y_batch = y_train_shuffle[i:i + batch_size]

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(X_batch)

        train_loss /= samples_train_size

        model.eval()
        with torch.no_grad():
            logits = model(X_val)
            val_loss = criterion(logits, y_val).item()

            predictions = logits.argmax(dim=1)
            accuracy = (
                torch.sum(predictions == y_val) / samples_val_size
            ).item()

        scheduler.step(val_loss)

        if accuracy > best_accuracy or (
            accuracy == best_accuracy and val_loss < best_val_loss
        ):
            best_accuracy = accuracy
            best_val_loss = val_loss
            best_weights = deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_accuracy': accuracy
        })

        if bad_epochs >= patience:
            break

    # Восстанавливаем лучшую версию модели
    model.load_state_dict(best_weights)

    return history