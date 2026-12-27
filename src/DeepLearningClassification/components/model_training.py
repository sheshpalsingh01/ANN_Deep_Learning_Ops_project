import tensorflow as tf


def train_model(arrays, settings, seed, run_dir):
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(arrays["x_train"].shape[1],)),
        *[tf.keras.layers.Dense(units, activation="relu") for units in settings["hidden_units"]],
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=settings["learning_rate"]),
        loss="binary_crossentropy", metrics=["accuracy"],
    )
    history = model.fit(
        arrays["x_train"], arrays["y_train"],
        validation_data=(arrays["x_validation"], arrays["y_validation"]),
        epochs=settings["epochs"], batch_size=settings["batch_size"], verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=settings["patience"], restore_best_weights=True
        )],
    )
    model.save(run_dir / "model.keras")
    return history.history
