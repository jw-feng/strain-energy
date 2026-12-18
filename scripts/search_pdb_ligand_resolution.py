#!/usr/bin/env python3
"""Search RCSB PDB for entries with resolution <= threshold and >=1 bound
small-molecule (non-polymer) ligand. Writes a CSV of pdb_id,resolution.
"""
import argparse
import csv
import sys
import time

import requests

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
PAGE_SIZE = 1000
GRAPHQL_BATCH = 1000


def build_query(resolution_max: float) -> dict:
    return {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": resolution_max,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.nonpolymer_entity_count",
                        "operator": "greater",
                        "value": 0,
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": PAGE_SIZE},
            "results_content_type": ["experimental"],
        },
    }


def fetch_all_ids(resolution_max: float) -> list[str]:
    query = build_query(resolution_max)
    ids: list[str] = []
    start = 0
    total = None
    while total is None or start < total:
        query["request_options"]["paginate"]["start"] = start
        resp = requests.post(SEARCH_URL, json=query, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        total = data["total_count"]
        result_set = data.get("result_set", [])
        if not result_set:
            break
        ids.extend(hit["identifier"] for hit in result_set)
        start += PAGE_SIZE
        print(f"  fetched {len(ids)}/{total} ids", file=sys.stderr)
    return ids


def fetch_resolutions(pdb_ids: list[str]) -> dict[str, float]:
    query = """
    query ($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        rcsb_entry_info {
          resolution_combined
        }
      }
    }
    """
    resolutions: dict[str, float] = {}
    for i in range(0, len(pdb_ids), GRAPHQL_BATCH):
        batch = pdb_ids[i : i + GRAPHQL_BATCH]
        for attempt in range(3):
            resp = requests.post(
                GRAPHQL_URL,
                json={"query": query, "variables": {"ids": batch}},
                timeout=60,
            )
            if resp.ok:
                break
            time.sleep(2 * (attempt + 1))
        resp.raise_for_status()
        payload = resp.json()
        for entry in payload["data"]["entries"]:
            if entry is None:
                continue
            res_combined = entry["rcsb_entry_info"]["resolution_combined"]
            if res_combined:
                # resolution_combined can hold multiple values per entry (e.g.
                # multiple datasets/methods); report the best (minimum) one.
                resolutions[entry["rcsb_id"]] = min(res_combined)
        print(f"  resolved {len(resolutions)}/{len(pdb_ids)} resolutions", file=sys.stderr)
    return resolutions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resolution",
        type=float,
        default=2.0,
        help="Maximum resolution in Angstroms (default: 2.0)",
    )
    parser.add_argument(
        "-out",
        "--out",
        required=True,
        help="Output CSV path (columns: pdb_id,resolution)",
    )
    args = parser.parse_args()

    print(f"Querying RCSB search API for resolution <= {args.resolution} with ligand...", file=sys.stderr)
    pdb_ids = fetch_all_ids(args.resolution)
    print(f"Found {len(pdb_ids)} matching entries. Fetching resolutions...", file=sys.stderr)
    resolutions = fetch_resolutions(pdb_ids)

    rows = sorted(
        ((pdb_id, resolutions[pdb_id]) for pdb_id in pdb_ids if pdb_id in resolutions),
        key=lambda row: row[0],
    )
    missing = len(pdb_ids) - len(rows)
    if missing:
        print(f"Warning: {missing} entries had no resolution_combined value, skipped", file=sys.stderr)

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pdb_id", "resolution"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
