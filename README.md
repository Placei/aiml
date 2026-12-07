    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import matplotlib.pyplot as plt

    # Load dataset
    X, y = fetch_california_housing(return_X_y=True)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
    )

    # Create models
    models = {
    "Linear Regression": LinearRegression(),
    "Polynomial Regression": make_pipeline(
        PolynomialFeatures(degree=2), LinearRegression()
    )
    }

    # Train, predict, evaluate and plot
    for name, model in models.items():

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Evaluation
    print("\n", name)
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))

    # Graph
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, alpha=0.3, label="Predictions")
    plt.plot([0, 5], [0, 5], 'r--', label="Perfect Prediction")
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(name)
    plt.legend()
    plt.grid()
    plt.show()
