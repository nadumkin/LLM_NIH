import json
from pathlib import Path

def aggregate_results(
    input_dir: str,
    output_file: str = "niah_all_results.json",
):
    input_dir = Path(input_dir)
    results = []

    for json_file in input_dir.rglob("*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            def clean_record(record: dict):
                # удалить model_response, если присутствует
                record.pop("model_response", None)
                record["_source_file"] = json_file.name
                return record

            if isinstance(data, list):
                for item in data:
                    results.append(item)
            else:
                results.append(data)

        except Exception as e:
            print(f"[WARN] Failed to read {json_file}: {e}")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(results)} records to {output_file}")


if __name__ == "__main__":
    aggregate_results(
        input_dir="meta-llama/",   # папка с json
        output_file="niah_all_results.json"
    )
