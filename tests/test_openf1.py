from f1telemetry import SessionRef
from f1telemetry.ingestion import openf1

SESSIONS = [
    {
        "session_key": 1,
        "location": "Spa-Francorchamps",
        "circuit_short_name": "Spa",
        "country_name": "Belgium",
        "date_start": "2024-07-28T13:00:00+00:00",
    },
    {
        "session_key": 9590,
        "location": "Monza",
        "circuit_short_name": "Monza",
        "country_name": "Italy",
        "date_start": "2024-09-01T13:00:00+00:00",
    },
]


def fake_get(path, **params):
    if path == "sessions":
        assert params == {"year": 2024, "session_name": "Race"}
        return SESSIONS
    if path == "drivers":
        return [
            {
                "driver_number": 16,
                "name_acronym": "LEC",
                "full_name": "Charles LECLERC",
                "team_name": "Ferrari",
                "team_colour": "E8002D",
            },
            {"driver_number": 4, "name_acronym": "NOR", "team_name": "McLaren"},
            {"driver_number": 16, "name_acronym": "LEC", "team_name": "Ferrari"},
        ]
    if path == "car_data":
        return [
            {
                "date": "2024-09-01T13:00:01.500000+00:00",
                "speed": 280,
                "rpm": 11000,
                "n_gear": 7,
                "throttle": 99,
                "brake": 0,
                "drs": 8,
            },
            {"date": "2024-09-01T13:00:02+00:00", "speed": None},
        ]
    raise AssertionError(path)


def test_load_openf1_maps_rows(monkeypatch):
    monkeypatch.setattr(openf1, "_get", fake_get)
    samples = list(openf1.load_openf1(SessionRef.parse("2024:Monza:R")))
    assert [s.driver for s in samples] == ["4", "16"]
    s = samples[0]
    assert (s.session_key, s.session_time_ms, s.speed_kph, s.gear, s.brake, s.drs) == (
        "2024-monza-R",
        1500,
        280.0,
        7,
        False,
        8,
    )


def test_load_openf1_skips_pre_session_samples(monkeypatch):
    def get(path, **params):
        if path == "car_data":
            return [{"date": "2024-09-01T12:59:00+00:00", "speed": 100}]
        return fake_get(path, **params)

    monkeypatch.setattr(openf1, "_get", get)
    assert list(openf1.load_openf1(SessionRef.parse("2024:Monza:R"))) == []


def test_load_openf1_drivers_maps_and_dedupes(monkeypatch):
    monkeypatch.setattr(openf1, "_get", fake_get)
    drivers = openf1.load_openf1_drivers(SessionRef.parse("2024:Monza:R"))
    assert [(d.driver, d.acronym, d.team) for d in drivers] == [
        ("4", "NOR", "McLaren"),
        ("16", "LEC", "Ferrari"),
    ]
    assert drivers[0].team_colour == ""
    assert drivers[0].session_key == "2024-monza-R"
