from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests
import yaml
from understatapi import UnderstatClient

from leagues import alias_team, harmonize_team_names

TEAM_MAP = {
    "Manchester United": "Man United",
    "Manchester Utd": "Man United",
    "Man Utd": "Man United",
    "Manchester City": "Man City",
    "Newcastle United": "Newcastle",
    "Newcastle Utd": "Newcastle",
    "Tottenham Hotspur": "Tottenham",
    "Spurs": "Tottenham",
    "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves",
    "Brighton and Hove Albion": "Brighton",
    "Nottingham Forest": "Nott'm Forest",
    "Nott'ham Forest": "Nott'm Forest",
    "Leicester City": "Leicester",
    "Leeds United": "Leeds",
    "Norwich City": "Norwich",
    "Ipswich": "Ipswich Town",
    "Hull": "Hull City",
    "Coventry": "Coventry City",
}

FD_BASE = "https://www.football-data.co.uk/mmz4281/{code}/{division}.csv"

ODDS_COLUMNS = [
    "B365_Home", "B365_Draw", "B365_Away",
    "Pinnacle_Home", "Pinnacle_Draw", "Pinnacle_Away",
    "B365_Over2_5", "B365_Under2_5",
    "Pinnacle_Over2_5", "Pinnacle_Under2_5",
    "Pinnacle_Close_Over2_5", "Pinnacle_Close_Under2_5",
]


def normalize_team(name: object) -> str:
    value = str(name).strip()
    if value in TEAM_MAP:
        return TEAM_MAP[value]
    return alias_team(value)


def season_label(start_year: int) -> str:
    return f"{start_year}/{str(start_year + 1)[-2:]}"


def season_code(start_year: int) -> str:
    return f"{str(start_year)[-2:]}{str(start_year + 1)[-2:]}"


def ensure_dirs(cfg: dict) -> None:
    Path(cfg["paths"]["raw_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["processed_dir"]).mkdir(parents=True, exist_ok=True)


def fetch_football_data(start_year: int, division: str, raw_dir: str) -> pd.DataFrame:
    url = FD_BASE.format(code=season_code(start_year), division=division)
    out = Path(raw_dir) / f"football_data_{division}_{season_code(start_year)}.csv"
    last_exc: Exception | None = None

    for attempt in range(1, 4):
        try:
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            if not response.content:
                raise RuntimeError("Football-Data returned an empty response")
            out.write_bytes(response.content)
            break
        except (requests.RequestException, RuntimeError) as exc:
            last_exc = exc
            print(f"WARNING: Football-Data fetch failed for {season_label(start_year)} on attempt {attempt}/3: {exc}")
            if attempt < 3:
                time.sleep(5 * attempt)
    else:
        if out.exists() and out.stat().st_size > 0:
            print(f"WARNING: using cached Football-Data file for {season_label(start_year)} after live fetch failed: {out}")
        else:
            raise RuntimeError(f"Football-Data unavailable for {season_label(start_year)} and no cached file exists") from last_exc

    df = pd.read_csv(out)
    required = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Football-Data missing columns: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="raise").dt.normalize()
    df["HomeTeam"] = df["HomeTeam"].map(normalize_team)
    df["AwayTeam"] = df["AwayTeam"].map(normalize_team)

    wanted = [
        "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
        "B365H", "B365D", "B365A", "PSH", "PSD", "PSA",
        "B365>2.5", "B365<2.5", "P>2.5", "P<2.5", "PC>2.5", "PC<2.5",
    ]
    wanted = [c for c in wanted if c in df.columns]
    df = df[wanted].copy()
    df = df.rename(columns={
        "B365H": "B365_Home",
        "B365D": "B365_Draw",
        "B365A": "B365_Away",
        "PSH": "Pinnacle_Home",
        "PSD": "Pinnacle_Draw",
        "PSA": "Pinnacle_Away",
        "B365>2.5": "B365_Over2_5",
        "B365<2.5": "B365_Under2_5",
        "P>2.5": "Pinnacle_Over2_5",
        "P<2.5": "Pinnacle_Under2_5",
        "PC>2.5": "Pinnacle_Close_Over2_5",
        "PC<2.5": "Pinnacle_Close_Under2_5",
    })
    df.insert(0, "Season", season_label(start_year))
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df["TotalGoals"] = df["FTHG"] + df["FTAG"]
    df["Over2_5_Result"] = (df["TotalGoals"] >= 3).astype("Int64")
    return df


def _team_title(value: object) -> str:
    if isinstance(value, dict):
        return str(value.get("title") or value.get("name") or value.get("team") or "").strip()
    return str(value).strip()


def _num(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _archived_understat_epl(start_year: int) -> pd.DataFrame:
    """Read an independent historical mirror of Understat's published EPL xG."""
    from io import BytesIO

    url = f"https://www.xgtables.io/history/epl/{start_year}/fixtures.csv"
    response = requests.get(url, timeout=45)
    response.raise_for_status()
    source = pd.read_csv(BytesIO(response.content))
    required = {"date", "home", "away", "score", "understat_id",
                "home_published_xg", "away_published_xg"}
    if not required.issubset(source.columns):
        raise ValueError(f"Historical xG archive missing columns: {sorted(required - set(source.columns))}")
    scores = source["score"].astype(str).str.extract(r"^\s*(\d+)\s*[-–—:]\s*(\d+)\s*$")
    df = pd.DataFrame({
        "Season": season_label(start_year),
        "Date": pd.to_datetime(source["date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize(),
        "HomeTeam": source["home"].map(normalize_team),
        "AwayTeam": source["away"].map(normalize_team),
        "Understat_FTHG": pd.to_numeric(scores[0], errors="coerce"),
        "Understat_FTAG": pd.to_numeric(scores[1], errors="coerce"),
        "Home_xG": pd.to_numeric(source["home_published_xg"], errors="coerce"),
        "Away_xG": pd.to_numeric(source["away_published_xg"], errors="coerce"),
        "UnderstatMatchId": source["understat_id"],
    })
    key = ["Season", "Date", "HomeTeam", "AwayTeam"]
    # Complete EPL historical seasons contain 380 distinct fixtures.
    if (len(df) != 380 or df.duplicated(key).any()
            or df["UnderstatMatchId"].duplicated().any()
            or df[["Date", "Understat_FTHG", "Understat_FTAG", "UnderstatMatchId"]].isna().any().any()
            or source[["home", "away"]].isna().any().any()
            or not df["Date"].dt.year.isin([start_year, start_year + 1]).all()
            or (df[["Home_xG", "Away_xG"]] < 0).any().any()
            or df[["Home_xG", "Away_xG"]].notna().all(axis=1).sum() < 375):
        raise ValueError(f"Historical EPL archive failed integrity checks for {start_year}")
    df = df.dropna(subset=["Home_xG", "Away_xG"])
    return df.sort_values(key).reset_index(drop=True)


def fetch_understat_xg(start_year: int, raw_dir: str, league: str = "EPL") -> pd.DataFrame:
    print(f"  Understat {league} {season_label(start_year)} league match data")
    out = Path(raw_dir) / f"understat_{league}_{season_code(start_year)}.csv"
    for attempt in range(1, 3):
        try:
            with UnderstatClient() as client:
                matches = client.league(league=league).get_match_data(season=str(start_year), timeout=30)
            if not isinstance(matches, list) or not matches:
                raise ValueError("Understat returned no match data")
            break
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            print(f"WARNING: Understat {league} {start_year} attempt {attempt}/2 failed: {exc}")
            if attempt == 1:
                time.sleep(3)
    else:
        # The archive preserves Understat's published match xG, not another
        # provider's xG or shot-summed estimates. Never use it for live seasons.
        if league == "EPL" and 2017 <= start_year <= 2025:
            try:
                df = _archived_understat_epl(start_year)
                df.to_csv(out, index=False)
                print(f"WARNING: using archived Understat published xG for EPL {start_year}: {len(df)} matches")
                return df
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                raise RuntimeError(f"Understat and historical archive unavailable for EPL {start_year}") from exc
        raise RuntimeError(f"Understat unavailable for {league} {start_year}; no approved historical archive for this season")

    rows = []
    for m in matches:
        home = _team_title(m.get("h"))
        away = _team_title(m.get("a"))
        date = m.get("datetime") or m.get("date")
        goals = m.get("goals") or {}
        xg = m.get("xG") or m.get("xg") or {}

        if not home or not away or not date:
            continue

        rows.append({
            "Season": season_label(start_year),
            "Date": pd.to_datetime(date, errors="coerce").normalize(),
            "HomeTeam": normalize_team(home),
            "AwayTeam": normalize_team(away),
            "Understat_FTHG": _num(goals.get("h") if isinstance(goals, dict) else None),
            "Understat_FTAG": _num(goals.get("a") if isinstance(goals, dict) else None),
            "Home_xG": _num(xg.get("h") if isinstance(xg, dict) else None),
            "Away_xG": _num(xg.get("a") if isinstance(xg, dict) else None),
            "UnderstatMatchId": m.get("id"),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"Understat response for {start_year} could not be parsed")

    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "Home_xG", "Away_xG"])
    df = (
        df.sort_values(["Date", "HomeTeam", "AwayTeam"])
        .drop_duplicates(["Season", "Date", "HomeTeam", "AwayTeam"])
        .reset_index(drop=True)
    )

    out = Path(raw_dir) / f"understat_{league}_{season_code(start_year)}.csv"
    df.to_csv(out, index=False)
    return df


def _football_data_from_understat(xg: pd.DataFrame, start_year: int) -> pd.DataFrame:
    """Construct the minimum historical match frame needed by the model when Football-Data is down.

    Understat remains the source for scores and xG. Historical bookmaker columns are left missing,
    so market-specific audits can be skipped rather than fabricating odds.
    """
    fd = xg[["Season", "Date", "HomeTeam", "AwayTeam", "Understat_FTHG", "Understat_FTAG"]].copy()
    fd = fd.rename(columns={"Understat_FTHG": "FTHG", "Understat_FTAG": "FTAG"})
    fd["FTHG"] = pd.to_numeric(fd["FTHG"], errors="coerce")
    fd["FTAG"] = pd.to_numeric(fd["FTAG"], errors="coerce")
    for col in ODDS_COLUMNS:
        fd[col] = pd.NA
    fd["TotalGoals"] = fd["FTHG"] + fd["FTAG"]
    fd["Over2_5_Result"] = (fd["TotalGoals"] >= 3).astype("Int64")
    print(
        f"WARNING: Football-Data unavailable for {season_label(start_year)}; "
        "using Understat scores/xG for model training. Historical bookmaker odds are unavailable for this run."
    )
    return fd


def build_master(cfg: dict) -> pd.DataFrame:
    ensure_dirs(cfg)
    fd_frames = []
    xg_frames = []
    fallback_seasons: list[str] = []
    league = str(cfg.get("league", "EPL"))

    for year in range(int(cfg["start_season"]), int(cfg["end_season"]) + 1):
        print(f"Understat {season_label(year)}")
        xg_year = fetch_understat_xg(year, cfg["paths"]["raw_dir"], league)
        xg_frames.append(xg_year)

        print(f"Football-Data {season_label(year)}")
        try:
            fd_year = fetch_football_data(year, cfg["football_data_division"], cfg["paths"]["raw_dir"])
        except RuntimeError as exc:
            print(f"WARNING: {exc}")
            fd_year = _football_data_from_understat(xg_year, year)
            fallback_seasons.append(season_label(year))
        fd_frames.append(fd_year)

    fd = pd.concat(fd_frames, ignore_index=True)
    xg = pd.concat(xg_frames, ignore_index=True)
    key = ["Season", "Date", "HomeTeam", "AwayTeam"]

    if fd.duplicated(key).any():
        raise RuntimeError("Duplicate historical match keys detected")
    learned_names: dict[str, str] = {}
    if league != "EPL":
        # Alias maps cover known spellings; anything new (e.g. a promoted club)
        # is matched to its Football-Data name by shared fixtures.
        xg, learned_names = harmonize_team_names(fd, xg)
        if learned_names:
            print(f"Reconciled Understat team names by fixture overlap: {learned_names}")
    if xg.duplicated(key).any():
        raise RuntimeError("Duplicate Understat match keys detected")

    master = fd.merge(xg, on=key, how="left", validate="one_to_one")
    master["score_source_mismatch"] = (
        master["Understat_FTHG"].notna()
        & master["Understat_FTAG"].notna()
        & ((master["FTHG"] != master["Understat_FTHG"]) | (master["FTAG"] != master["Understat_FTAG"]))
    ).astype(int)

    master = master.sort_values(key).reset_index(drop=True)
    master.to_csv(cfg["paths"]["master"], index=False)

    report = {
        "rows": int(len(master)),
        "duplicates": int(master.duplicated(key).sum()),
        "missing_scores": int((master["FTHG"].isna() | master["FTAG"].isna()).sum()),
        "xg_complete": int((master["Home_xG"].notna() & master["Away_xG"].notna()).sum()),
        "missing_xg": int((master["Home_xG"].isna() | master["Away_xG"].isna()).sum()),
        "score_mismatches": int(master["score_source_mismatch"].sum()),
        "football_data_fallback_seasons": fallback_seasons,
        "historical_market_odds_complete": len(fallback_seasons) == 0,
        "league": league,
        "reconciled_team_names": learned_names,
        "teams_missing_xg": {
            str(team): int(n)
            for team, n in pd.concat([
                master.loc[master["Home_xG"].isna(), "HomeTeam"],
                master.loc[master["Away_xG"].isna(), "AwayTeam"],
            ]).value_counts().items()
        },
        "by_season": {},
    }
    for season, g in master.groupby("Season"):
        report["by_season"][str(season)] = {
            "matches": int(len(g)),
            "xg_complete": int((g["Home_xG"].notna() & g["Away_xG"].notna()).sum()),
            "missing_xg": int((g["Home_xG"].isna() | g["Away_xG"].isna()).sum()),
        }

    if report["missing_xg"] and league != "EPL":
        print(f"WARNING: {report['missing_xg']} {league} matches lack xG; teams: {report['teams_missing_xg']}")
    Path(cfg["paths"]["validation"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return master


def load_config(path: str = "config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    config = load_config()
    result = build_master(config)
    print(f"Built {len(result)} master matches -> {config['paths']['master']}")
