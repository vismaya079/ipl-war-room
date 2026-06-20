
"""
json_to_csv.py
Converts IPL JSON match files → ipl_processed.csv
Place this in /notebook/ and run: python json_to_csv.py
"""
 
import json, os, pandas as pd
 
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON_DIR  = os.path.join(BASE_DIR, "data", "json_files")
OUT_CSV   = os.path.join(BASE_DIR, "data", "ipl_processed.csv")
 
rows = []
 
for fname in os.listdir(JSON_DIR):
    if not fname.endswith(".json"):
        continue
    match_id = fname.replace(".json", "")
 
    with open(os.path.join(JSON_DIR, fname)) as f:
        d = json.load(f)
 
    info         = d["info"]
    winner       = info.get("outcome", {}).get("winner", "")
    toss_winner  = info.get("toss", {}).get("winner", "")
    toss_decision= info.get("toss", {}).get("decision", "")
    venue        = info.get("venue", "")
    season_raw   = str(info.get("season", ""))
    season       = int(season_raw[:4])           # handles "2020/21" format
 
    for inn_num, inn in enumerate(d.get("innings", [])):
        batting_team = inn.get("team", "")
        for over_obj in inn.get("overs", []):
            over = over_obj["over"]
            for ball in over_obj.get("deliveries", []):
                rows.append({
                    "match_id":      match_id,
                    "season":        season,
                    "innings":       inn_num + 1,
                    "batting_team":  batting_team,
                    "over":          over,
                    "batter":        ball.get("batter", ""),
                    "bowler":        ball.get("bowler", ""),
                    "runs":          ball["runs"]["batter"],
                    "extras":        ball["runs"]["extras"],
                    "total_runs":    ball["runs"]["total"],
                    "wicket":        1 if "wickets" in ball else 0,
                    "toss_winner":   toss_winner,
                    "toss_decision": toss_decision,
                    "winner":        winner,
                    "venue":         venue,
                })
 
df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"✅ Saved {len(df):,} rows → {OUT_CSV}")
print(f"   Seasons: {sorted(df['season'].unique())}")
print(f"   Matches: {df['match_id'].nunique()}")