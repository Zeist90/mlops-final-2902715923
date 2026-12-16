import numpy as np
from sklearn.metrics import f1_score
from train import load_data, train_model

MIN_F1 = 0.70

def test_data_shape():
    X_train, X_test, _, _ = load_data()
    assert X_train.shape[1] == 5
    assert len(X_train) + len(X_test) == 10000

def test_no_missing_values():
    X_train, X_test, y_train, y_test = load_data()
    assert not X_train.isna().any().any()
    assert not X_test.isna().any().any()
    assert not y_train.isna().any()
    assert not y_test.isna().any()

def test_prediction_shape_and_values():
    X_train, X_test, y_train, _ = load_data()
    preds = train_model(X_train, y_train).predict(X_test)
    assert len(preds) == len(X_test)
    assert set(np.unique(preds)) <= {0, 1}

def test_f1_above_threshold():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    f1 = f1_score(y_test, preds)
    assert f1 >= MIN_F1, f"F1 score {f1:.4f} is below {MIN_F1}"
