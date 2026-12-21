import pytest

from fraud_detection.config import get_settings


def test_defaults_point_at_local_data(monkeypatch):
    monkeypatch.delenv("FRAUD_DATA_SOURCE", raising=False)
    settings = get_settings()
    assert settings.data_source == "local"
    assert settings.aws_region == "us-east-2"


def test_environment_variables_override_defaults(monkeypatch):
    # monkeypatch sets an environment variable for this test only.
    monkeypatch.setenv("FRAUD_DATA_SOURCE", "S3")
    monkeypatch.setenv("FRAUD_BUCKET_NAME", "some-other-bucket")
    settings = get_settings()
    assert settings.data_source == "s3"
    assert settings.bucket_name == "some-other-bucket"


def test_unknown_data_source_is_rejected(monkeypatch):
    monkeypatch.setenv("FRAUD_DATA_SOURCE", "ftp")
    with pytest.raises(ValueError, match="FRAUD_DATA_SOURCE"):
        get_settings()


def test_live_system_names_have_defaults_and_overrides(monkeypatch):
    monkeypatch.setenv("FRAUD_STREAM_NAME", "other-stream")
    settings = get_settings()
    assert settings.stream_name == "other-stream"
    assert settings.predictions_table == "fraud-predictions"
    assert settings.monitoring_prefix == "monitoring"
