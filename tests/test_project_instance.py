
import copy

import pytest

from src.project_instance import (
    generate_project_settings,
    validate_project_settings,
)


@pytest.fixture
def members():
    return [
        ("Abeera Farhan", "458060"),
        ("Maryam Fatima", "486678"),
        ("Syeda Hania Batool", "462945"),
    ]


@pytest.fixture
def instance():
    return {
        "instance_id": "ba0a4959",
        "grid_size": 28,
    }


def test_generation_is_deterministic(instance, members):
    first = generate_project_settings(instance, members)
    second = generate_project_settings(instance, members)

    assert first == second


def test_generation_links_existing_city(instance, members):
    settings = generate_project_settings(instance, members)

    assert settings["instance_id"] == instance["instance_id"]


def test_generation_contains_all_team_members(instance, members):
    settings = generate_project_settings(instance, members)

    assert settings["team"] == [
        {"full_name": name, "cms_id": cms}
        for name, cms in members
    ]


def test_required_project_settings_are_present(instance, members):
    settings = generate_project_settings(instance, members)

    project = settings["project"]

    assert project["fleet"]["vehicle_count"] >= 1
    assert project["fleet"]["vehicle_capacity"] >= 1
    assert project["fleet"]["charging_bays"] >= 1

    assert project["parcels"]["parcels_per_day"] >= 1
    assert len(project["parcels"]["classes"]) >= 1

    assert project["schedule"]["time_slots"] >= 1
    assert len(project["risk"]["additional_causes"]) == 2
    assert len(project["disruptions"]) == 3


def test_valid_settings_pass_validation(instance, members):
    settings = generate_project_settings(instance, members)

    assert validate_project_settings(settings, instance) is True


def test_wrong_city_is_rejected(instance, members):
    settings = generate_project_settings(instance, members)
    settings["instance_id"] = "12345678"

    with pytest.raises(ValueError, match="different OEL city"):
        validate_project_settings(settings, instance)


def test_missing_disruption_is_rejected(instance, members):
    settings = generate_project_settings(instance, members)
    settings["project"]["disruptions"].pop()

    with pytest.raises(ValueError, match="three disruption"):
        validate_project_settings(settings, instance)


def test_missing_risk_cause_is_rejected(instance, members):
    settings = generate_project_settings(instance, members)
    settings["project"]["risk"]["additional_causes"].pop()

    with pytest.raises(ValueError, match="two additional risk"):
        validate_project_settings(settings, instance)


def test_settings_copy_the_instructor_project_extension(instance, members):
    from oel_instance import make_project_extension

    settings = generate_project_settings(instance, members)
    official = make_project_extension([cms for _, cms in members])
    project = settings["project"]
    assert project["fleet"]["vehicle_capacity"] == official["vehicle_capacity"]
    assert project["fleet"]["vehicle_capabilities"] == official["vehicle_capabilities"]
    assert project["parcels"]["parcels_per_day"] == official["parcels_per_day"]
    assert project["parcels"]["stress_test_size"] == official["stress_test_parcels"]
    assert project["schedule"]["time_slots"] == official["horizon_slots"]
    assert project["risk"]["additional_causes"] == official["bn_extra_causes"]
    assert project["risk"]["risk_factor"] == official["risk_lambda"]
    assert [(e["slot"], e["type"], e["target"]) for e in project["disruptions"]] == [
        (e["slot"], e["type"], e["target"]) for e in official["disruptions"]]
