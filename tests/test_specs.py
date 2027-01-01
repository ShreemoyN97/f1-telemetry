import pytest

pd = pytest.importorskip("pandas")

from f1telemetry.ingestion.specs import infobox, specs_row  # noqa: E402

PAGE = """Intro.
{{Infobox racing car
| name = McLaren MCL38
| front_suspension = Carbon fibre [[pull-rod suspension]] legs<ref name="TT">x</ref>
| rear_suspension = Carbon fibre [[push-rod suspension|push-rod]] legs
| gearbox_name = McLaren
| brakes = [[Brembo]] 6 piston calipers
| weight = {{convert|798|kg|lb}} (including driver)
| drivers = {{ubl|Norris|Piastri}}
}}
Body."""


def test_the_infobox_reads_as_plain_text():
    fields = infobox(PAGE)
    assert fields["front_suspension"] == "Carbon fibre pull-rod suspension legs"
    assert fields["rear_suspension"] == "Carbon fibre push-rod legs"
    assert fields["weight"] == "798 kg (including driver)"
    assert infobox("No box here") == {}
    short = PAGE.replace("{{Infobox racing car", "{{Racing car")
    assert infobox(short)["gearbox_name"] == "McLaren"


def test_a_cars_specs():
    car = pd.Series(
        {"season": 2024, "key": "mclaren", "chassis": "McLaren MCL38", "engine_maker": "mercedes"}
    )
    row = specs_row(car, infobox(PAGE))
    assert (row["front_pullrod"], row["rear_pullrod"]) == (1.0, 0.0)
    assert row["own_gearbox"] == 1.0 and row["works_engine"] == 0.0
    assert row["engine_mercedes"] == 1.0 and row["engine_ferrari"] == 0.0
    assert row["brake_maker"] == "brembo"
    haas = car.copy()
    haas["key"], haas["engine_maker"] = "haas", "ferrari"
    assert specs_row(haas, {"gearbox_name": "Ferrari"})["own_gearbox"] == 0.0
    assert specs_row(car.copy().replace({"mclaren": "mercedes"}), {})["works_engine"] == 1.0
