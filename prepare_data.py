"""Optional: rebuild the four participant tables from the published raw files."""

import csv
import re
import sys
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / "data"

# group the three recordings by speaker before averaging jitter and shimmer
# the studies use different column names, and only the main study needs jitter
# multiplied by 100 to put both on the same percent scale
def voice(file, development):
    groups = defaultdict(list)
    if development:
        next(file)  # skip the group headings so the next row gives the real column names
        id_col, label_col, jitter_col, shimmer_col = "id", "class", "locPctJitter", "locShimmer"
    else:
        id_col, label_col, jitter_col, shimmer_col = "ID", "Status", "Jitter_rel", "Shim_loc"
    for row in csv.DictReader(file):
        groups[row[id_col]].append(row)
    for pid in groups if development else sorted(groups):
        rows = groups[pid]
        labels = {int(r[label_col]) for r in rows}
        if len(rows) != 3 or len(labels) != 1:
            raise ValueError(f"Inconsistent recordings for speaker {pid}")
        jitter = mean(float(r[jitter_col]) for r in rows)
        shimmer = mean(float(r[shimmer_col]) for r in rows)
        yield dict(id=pid, label=labels.pop(), jitter_pct=jitter * (100 if development else 1),
                   shimmer=shimmer)

# count a foot contact when the force rises from below 20 newtons to 20 or more
# look for left, right, left, right in order. the time from left to left is one
# left stride, and right to right gives the matching right stride
def contact_intervals(lines):
    events = []
    previous = None
    for line in lines:
        fields = line.split()
        forces = [float(fields[17]), float(fields[18])]
        if previous is not None:
            for foot in (0, 1):
                if previous[foot] < 20 <= forces[foot]:
                    events.append((foot, float(fields[0])))
        previous = forces
    for a, b, c, d in zip(events, events[1:], events[2:], events[3:]):
        if (a[0], b[0], c[0], d[0]) == (0, 1, 0, 1) and a[1] < b[1] < c[1] < d[1]:
            yield round(c[1] - a[1], 4), round(d[1] - b[1], 4)

# turn a whole walk into three numbers: typical stride time, how far the stride
# times usually are from that middle value, and how far apart the two feet's
# times are in a pair. use medians so one long stride doesn't count too much
def walk(pid, label, pairs, from_force):
    strides = [s for pair in pairs for s in pair]
    typical = median(strides)
    variability = median(abs(s - typical) for s in strides)
    difference = median(abs(l - r) for l, r in pairs)
    return dict(id=pid, label=label, stride_seconds=typical,
                variability=round(variability, 6) if from_force else variability,
                difference=round(difference, 6) if from_force else difference)


# use the usual walk files ending in _01, not the other walking tasks
# match each person's id to their group in demographics.txt before turning
# the force readings into stride times
def force_walks(path):
    with ZipFile(path) as archive:
        prefix = "gait-in-parkinsons-disease-1.0.0/"
        with archive.open(prefix + "demographics.txt") as file:
            labels = {r["ID"]: {"1": 1, "2": 0}[r["Group"]] for r in
                      csv.DictReader(TextIOWrapper(file), delimiter="\t") if r["ID"]}
        for name in sorted(archive.namelist()):
            match = re.fullmatch(r"((?:Ga|Ju|Si)(?:Co|Pt)\d+)_01\.txt", Path(name).name)
            if match:
                pid = match[1]
                with archive.open(name) as file:
                    yield walk(pid, labels[pid], list(contact_intervals(file)), True)


# the other walking study already gives times for each foot, so skip the force step
# take columns 2 and 3 from the control and parkinson's files to get the same three measurements
def interval_walks(folder):
    for prefix, total, label in [("control", 16, 0), ("park", 15, 1)]:
        for i in range(1, total + 1):
            pid = f"{prefix}{i}"
            lines = (folder / f"{pid}.ts").read_text().splitlines()
            yield walk(pid, label, [tuple(map(float, s.split()[1:3])) for s in lines], False)


# write the finished rows to a csv with the measurement names in the header
# that way the trees can run without opening all the original study files again
def save(name, records):
    rows = list(records)
    with (DATA / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "raw"
    with (raw / "pd_speech_features.csv").open() as f:
        save("voice_development", voice(f, True))
    with (raw / "ReplicatedAcousticFeatures-ParkinsonDatabase.csv").open() as f:
        save("voice_external", voice(f, False))
    save("gait_development", force_walks(raw / "gaitpdb-1.0.0.zip"))
    save("gait_external", interval_walks(raw / "gait"))
