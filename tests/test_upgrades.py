import pytest

pd = pytest.importorskip("pandas")

from f1telemetry.ingestion.upgrades import (  # noqa: E402
    page_team,
    parse_page,
    part_area,
    reason_kind,
    team_key,
    upgrade_features,
)


def word(text, x0, top):
    return {"text": text, "x0": x0, "top": top}


def test_a_page_is_read_by_its_rows_and_columns():
    walls = [73, 106, 185, 282, 531, 764]
    header = [word("Updated", 118, 162), word("Primary", 188, 162)]
    header += [word("Geometric", 284, 162), word("Brief", 536, 168)]
    rows = [
        # Text is centred in its cell, so a description can start above the number.
        word("Optimising", 531, 189),
        word("Performance", 196, 204),
        word("-", 256, 204),
        word("Subtle", 282, 204),
        word("1", 84, 211),
        word("Floor", 116, 211),
        word("Body", 141, 211),
        word("Local", 187, 218),
        word("Load", 211, 218),
        # A second row with its number left out.
        word("Rear", 116, 260),
        word("Wing", 141, 260),
        word("Circuit", 187, 260),
        word("specific", 220, 260),
        word("-", 260, 260),
        word("Drag", 187, 270),
        word("Range", 211, 270),
    ]
    parts, layout = parse_page(header + rows, rules=[155, 186, 244, 301], walls=walls)
    assert [(p["item"], p["component"], p["reason"], p["reason_kind"]) for p in parts] == [
        (1, "Floor Body", "Performance - Local Load", "performance"),
        (None, "Rear Wing", "Circuit specific - Drag Range", "circuit specific"),
    ]
    assert parts[0]["change"] == "Subtle"
    # A page with no header row keeps the layout of the page before.
    again, _ = parse_page(rows, rules=[186, 244], walls=walls, layout=layout)
    assert [p["component"] for p in again] == ["Floor Body"]


def test_the_team_is_the_line_after_the_title_or_before_the_table():
    title = "Car Presentation – British Grand Prix\n*SCUDERIA FERRARI HP*\nNo updates submitted"
    assert page_team(title) == "SCUDERIA FERRARI HP"
    assert page_team("MCLAREN FORMULA 1 TEAM\nUpdated Primary reason") == "MCLAREN FORMULA 1 TEAM"
    assert page_team("") is None


def test_teams_match_whatever_their_sponsors():
    assert team_key("VISA CASH APP RB FORMULA ONE TEAM") == team_key("RB") == "rb"
    assert team_key("Visa Cash App Racing Bulls") == team_key("Racing Bulls") == "rb"
    assert team_key("ORACLE RED BULL RACING") == team_key("Red Bull Racing") == "red_bull"
    assert team_key("Stake F1 Team KICK Sauber") == team_key("Kick Sauber") == "sauber"


def test_upgrade_features_count_parts_and_races_since():
    parts = pd.DataFrame(
        {
            "season": 2024,
            "round": [1, 1, 3],
            "team": "McLaren",
            "item": [1, 2, 1],
            "reason_kind": ["performance", "circuit specific", "circuit specific"],
            "component": ["Floor Body", "Beam Wing", "Coke/Engine Cover"],
            "change": "",
            "reason": ["Performance - Local Load", "Drag Range", "Cooling Range"],
        }
    )
    weekends = pd.DataFrame({"season": 2024, "round": [1, 2, 3], "team": "McLaren"})
    f = upgrade_features(parts, weekends).set_index("round")
    assert f["upgrade_parts"].tolist() == [2, 0, 1]
    assert f["upgrade_perf_parts"].tolist() == [1, 0, 0]
    assert f["upgrade_parts_season"].tolist() == [0, 2, 2]
    assert f["races_since_upgrade"].tolist() == [0, 1, 2]
    assert f["upgrade_floor_parts"].tolist() == [1, 0, 0]
    assert f["low_drag_parts"].tolist() == [1, 0, 0]
    assert f["extra_cooling_parts"].tolist() == [0, 0, 1]
    # Seasons before the documents began get no rows, so the features stay unknown.
    assert upgrade_features(parts, weekends.assign(season=2023)).empty


def test_parts_sort_into_car_areas():
    assert part_area("Beam Wing") == "beam_wing"
    assert part_area("Rear Wing Endplate") == "rear_wing"
    assert part_area("Coke/Engine Cover") == "cooling"
    assert part_area("Rear Corner") == "brake_ducts"
    assert part_area("", "The updated inlet geometry required a minor revision") == "cooling"
    assert part_area("Halo") == "other"
    assert reason_kind("Perform a n c e - Local L o a d") == "performance"
    assert reason_kind("Circuit specific – Drag Range") == "circuit specific"
