from models import build_dnn

model = build_dnn(X_train.shape[1])

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=512,
    class_weight=class_weights
)