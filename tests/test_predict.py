import json
import sys

import pytest

from heart_disease.predict import main, predict_file


def write(path, content, encoding="utf-8"):
    path.write_text(json.dumps(content), encoding=encoding)
    return path


def test_single_patient(tmp_path, stub_model_dir, patient):
    results = predict_file(write(tmp_path / "one.json", patient), stub_model_dir)
    assert len(results) == 1
    result = results[0]
    assert result["prediction"] == int(result["probability"] >= result["threshold"])
    assert result["model_version"].startswith("stub-")


def test_list_of_patients_and_unknown_ca_thal(tmp_path, stub_model_dir, patient):
    unknown = {**patient, "ca": None}
    del unknown["thal"]
    path = write(tmp_path / "two.json", [patient, unknown])
    assert len(predict_file(path, stub_model_dir)) == 2


def test_file_with_byte_order_mark(tmp_path, stub_model_dir, patient):
    path = write(tmp_path / "bom.json", patient, encoding="utf-8-sig")
    assert len(predict_file(path, stub_model_dir)) == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"age": 150}, "age: invalid values"),
        ({"cp": 9}, "cp: invalid values"),
        ({"chol": "high"}, "chol: must be a number"),
        ({"sex": True}, "sex: must be a number"),
        ({"age": None}, "age: missing"),
        ({"weight": 80}, "weight: unknown field"),
    ],
)
def test_invalid_patient_is_rejected(tmp_path, stub_model_dir, patient, change, message):
    path = write(tmp_path / "bad.json", [patient, {**patient, **change}])
    with pytest.raises(ValueError, match=f"patient 2: {message}"):
        predict_file(path, stub_model_dir)


def test_missing_required_field(tmp_path, stub_model_dir, patient):
    del patient["age"]
    with pytest.raises(ValueError, match="age: required"):
        predict_file(write(tmp_path / "bad.json", patient), stub_model_dir)


@pytest.mark.parametrize("content", [[], [5], "text"])
def test_wrong_json_shape(tmp_path, stub_model_dir, content):
    with pytest.raises(ValueError):
        predict_file(write(tmp_path / "bad.json", content), stub_model_dir)


def run_main(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["predict", *map(str, arguments)])
    return main()


def test_command_line_prints_json(tmp_path, stub_model_dir, patient, monkeypatch, capsys):
    path = write(tmp_path / "one.json", patient)
    assert run_main(monkeypatch, "--input", path, "--model-dir", stub_model_dir) == 0
    assert json.loads(capsys.readouterr().out)[0]["label"] in ("disease", "no_disease")


def test_command_line_fails_clearly(tmp_path, stub_model_dir, monkeypatch, capsys):
    missing = tmp_path / "missing.json"
    assert run_main(monkeypatch, "--input", missing, "--model-dir", stub_model_dir) == 1
    assert "missing.json" in capsys.readouterr().err
