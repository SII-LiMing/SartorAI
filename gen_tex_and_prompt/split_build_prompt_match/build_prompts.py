"""Build per-case split-aware GCD garment and body prompts."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any
import yaml

NECKLINE_MAP = {
    "CircleNeckHalf": "round neckline",
    "CurvyNeckHalf": "curved neckline",
    "VNeckHalf": "V-neckline",
    "SquareNeckHalf": "square neckline",
    "CircleArcNeckHalf": "curved neckline",
    "Bezier2NeckHalf": "curved neckline",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create one prompt JSON per GarmentCode case."
    )
    parser.add_argument(
        "--root", required=True, help="random_body directory or batch directory."
    )
    parser.add_argument("--log", required=True)
    return parser.parse_args()


def is_nullish(value: Any) -> bool:
    return value is None or str(value).strip().lower() in {"", "none", "null"}


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if is_nullish(value):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def get_v(data: dict[str, Any], path: list[str], default: Any = None) -> Any:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]

    if isinstance(cur, dict) and "v" in cur:
        value = cur["v"]
        return default if is_nullish(value) else value

    return default if is_nullish(cur) else cur


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def body_float(
    body: dict[str, Any],
    key: str,
) -> float:
    if key not in body or is_nullish(body[key]):
        raise KeyError(f"Missing body measurement: {key}")
    return float(body[key])


def with_indefinite_article(text: str) -> str:
    article = "an" if text[:1].lower() in "aeiou" else "a"
    return f"{article} {text}"


def clean_name(value: Any) -> str:
    if is_nullish(value):
        return ""

    text = str(value)
    replacements = {
        "FittedShirt": "top",
        "Shirt": "top",
        "StraightWB": "straight waistband",
        "FittedWB": "fitted waistband",
        "SkirtCircle": "circle skirt",
        "AsymmSkirtCircle": "asymmetric circle skirt",
        "GodetSkirt": "godet skirt",
        "Skirt2": "skirt",
        "SkirtManyPanels": "paneled skirt",
        "PencilSkirt": "pencil skirt",
        "SkirtLevels": "tiered skirt",
        "Pants": "pants",
        "CuffBand": "cuff band",
        "CuffSkirt": "ruffled cuff",
        "CuffBandSkirt": "banded ruffled cuff",
    }
    if text in replacements:
        return replacements[text]

    out = []
    for i, char in enumerate(text):
        if i > 0 and char.isupper() and text[i - 1].islower():
            out.append(" ")
        out.append(char)
    return "".join(out).replace("_", " ").replace("-", " ").lower()


def neckline_word(front_collar: Any, component_style: Any) -> str:
    """Describe known collar construction, without guessing its draped appearance."""
    component = str(component_style or "")
    if component == "Hood2Panels":
        return "hood"
    if component == "Turtle":
        # Turtle projects CircleNeckHalf on both sides, ignoring f_collar.
        return "round neckline with a collar band"
    if component not in {"", "NoPanelsCollar", "SimpleLapel"}:
        return ""

    neckline = NECKLINE_MAP.get(str(front_collar or ""), "")
    if component == "SimpleLapel":
        # A lapel panel does not establish a V-neck or a visible fold-over shape.
        return f"{neckline} with an attached collar" if neckline else "collar"
    return neckline


def pants_type_word(design: dict[str, Any], body: dict[str, Any]) -> str:
    length = get_v(design, ["pants", "length"])
    rise = get_v(design, ["pants", "rise"])
    # MetaGarment overrides the lower garment's rise for fitted tops.
    if "Fitted" in str(get_v(design, ["meta", "upper"], "")):
        rise = 1.0
    if length is None or rise is None:
        return "pants"

    nominal_length = (
        to_float(rise) * body_float(body, "hips_line")
        + to_float(length) * body_float(body, "_leg_length")
    )
    # Keep the coarse matching category, without claiming a worn hem position.
    return "shorts" if nominal_length / body_float(body, "_waist_level") < 0.58 else "pants"


def pants_cuff_word(design: dict[str, Any]) -> str:
    cuff_type = get_v(design, ["pants", "cuff", "type"])
    if cuff_type not in {"CuffBand", "CuffSkirt", "CuffBandSkirt"}:
        return ""

    length = get_v(design, ["pants", "length"])
    cuff_length = get_v(design, ["pants", "cuff", "cuff_len"])
    length_range = get_v(design, ["pants", "length", "range"])
    if length is None or cuff_length is None or not length_range:
        return ""

    # PantsHalf caps cuffs using the configured minimum length, not a fixed 0.2.
    effective_length = min(
        to_float(cuff_length), to_float(length) - to_float(length_range[0])
    )
    return "cuffs" if effective_length > 0 else ""


def bottom_type(bottom: Any) -> str:
    name = clean_name(bottom)
    if not name:
        return ""
    if "pants" in name or "shorts" in name:
        return "pants"
    if "skirt" in name:
        return "skirt"
    return name


def join_details(details: list[str]) -> str:
    if len(details) < 2:
        return "".join(details)
    if len(details) == 2:
        return " and ".join(details)
    return ", ".join(details[:-1]) + f", and {details[-1]}"


def make_upper_part(
    design: dict[str, Any],
    upper: Any,
    *,
    as_bodice: bool = False,
) -> dict[str, Any]:
    is_fitted = str(upper) == "FittedShirt"
    asymmetric = as_bool(get_v(design, ["left", "enable_asym"], False))
    sides = [design, design.get("left", {}) if asymmetric else design]
    strapless = [
        is_fitted and as_bool(get_v(side, ["shirt", "strapless"], False))
        for side in sides
    ]
    sleeves = [
        not bare and not as_bool(get_v(side, ["sleeve", "sleeveless"], False))
        for side, bare in zip(sides, strapless)
    ]

    words = []
    if all(strapless):
        words.append("strapless")
    elif not any(sleeves):
        words.append("sleeveless")
    if is_fitted:
        words.append("fitted")
    words.append("bodice" if as_bodice else clean_name(upper))
    prompt = " ".join(words)

    details = []
    if not any(strapless):
        necklines = [
            neckline_word(
                get_v(side, ["collar", "f_collar"]),
                # Shirt.eval_dep_params disables collar components for asymmetry.
                None if asymmetric else get_v(side, ["collar", "component", "style"]),
            )
            for side in sides
        ]
        if necklines[0] and necklines[0] == necklines[1]:
            details.append(with_indefinite_article(necklines[0]))
        # Differing half-collars need geometry to determine the combined neckline.

    sleeve_count = sum(sleeves)
    if sleeve_count:
        cuff_count = sum(
            has_sleeve
            and get_v(side, ["sleeve", "cuff", "type"])
            in {"CuffBand", "CuffSkirt", "CuffBandSkirt"}
            and to_float(get_v(side, ["sleeve", "cuff", "cuff_len"])) > 0
            for side, has_sleeve in zip(sides, sleeves)
        )
        sleeve_text = "one sleeve" if sleeve_count == 1 else "sleeves"
        if cuff_count:
            sleeve_text += " with cuffs" if cuff_count == 2 else " with a cuff"
        details.append(sleeve_text)

    if as_bool(get_v(design, ["shirt", "openfront"], False)):
        details.append("an open front")
    if details:
        prompt += " with " + join_details(details)
    return {
        "part_type": "bodice" if as_bodice else "top",
        "part_prompt": prompt,
    }


def make_bottom_part(
    design: dict[str, Any],
    bottom: Any,
    b_type: str,
    body: dict[str, Any],
) -> dict[str, Any]:
    bottom_name = str(bottom)

    # Nominal panel lengths do not reliably determine the worn hem's body landmark.
    if bottom_name == "Skirt2":
        prompt = "skirt"

    elif bottom_name == "SkirtCircle":
        prompt = "circle skirt"

    elif bottom_name == "AsymmSkirtCircle":
        prompt = "circle skirt"
        front_ratio = get_v(design, ["flare-skirt", "asymm", "front_length"])
        if front_ratio is not None:
            ratio = to_float(front_ratio, 1.0)
            if 0 < ratio < 1:
                prompt += " with a shorter front hem and a longer back hem"
            elif ratio > 1:
                prompt += " with a longer front hem and a shorter back hem"

    elif bottom_name == "SkirtManyPanels":
        prompt = "paneled skirt"

    elif bottom_name == "GodetSkirt":
        prompt = "skirt with godet inserts"

    elif bottom_name == "PencilSkirt":
        # Flare controls panel width, but does not establish the worn silhouette.
        prompt = "skirt"

        details = []
        if abs(to_float(get_v(design, ["pencil-skirt", "low_angle"]))) >= 8.0:
            details.append("an angled hem")
        for key, label, threshold in (
            ("front_slit", "front slit", 0.08),
            ("back_slit", "back slit", 0.20),
            ("left_slit", "left-side slit", 0.20),
            ("right_slit", "right-side slit", 0.20),
        ):
            if to_float(get_v(design, ["pencil-skirt", key])) >= threshold:
                details.append(f"a {label}")
        if details:
            prompt += " with " + join_details(details)

    elif bottom_name == "SkirtLevels":
        prompt = "tiered skirt"

    elif bottom_name == "Pants" or b_type == "pants":
        part_type = pants_type_word(design, body)
        prompt = part_type
        cuff_description = pants_cuff_word(design)
        if cuff_description:
            prompt += f" with {cuff_description}"
        return {
            "part_type": part_type,
            "part_prompt": prompt,
        }

    else:
        prompt = clean_name(bottom)
        return {
            "part_type": b_type,
            "part_prompt": prompt,
        }

    return {
        "part_type": "skirt",
        "part_prompt": prompt,
    }


def capitalize_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def compose_two_piece_prompt(
    upper_phrase: str,
    lower_phrase: str,
    relation: str,
) -> str:
    return capitalize_first(f"{upper_phrase}, {relation} {lower_phrase}")


def compose_single_piece_prompt(piece_phrase: str) -> str:
    return capitalize_first(piece_phrase)


def part_with_article(part: dict[str, Any]) -> str:
    prompt = part["part_prompt"]
    if part["part_type"] in {"pants", "shorts"}:
        return f"a pair of {prompt}"
    return with_indefinite_article(prompt)


def load_body_measurements(design_path: Path) -> dict[str, Any]:
    case_id = design_path.parent.name
    body_path = design_path.parent / f"{case_id}_body_measurements.yaml"
    if not body_path.is_file():
        raise FileNotFoundError(f"Body measurements not found: {body_path}")

    data = yaml.safe_load(body_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("body"), dict):
        raise ValueError(f"Invalid body measurements file: {body_path}")
    return data["body"]


def make_body_prompt(body: dict[str, Any]) -> str:
    return (
        f"A person {body_float(body, 'height'):.1f} cm tall with a "
        f"{body_float(body, 'bust'):.1f} cm bust, "
        f"{body_float(body, 'waist'):.1f} cm waist, "
        f"{body_float(body, 'hips'):.1f} cm hips, "
        f"{body_float(body, '_leg_length'):.1f} cm leg length, "
        f"and {body_float(body, 'arm_length'):.1f} cm arm length."
    )


def parse_design_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    design = data.get("design", data)
    body = load_body_measurements(path)

    upper = get_v(design, ["meta", "upper"])
    bottom = get_v(design, ["meta", "bottom"])
    waistband = get_v(design, ["meta", "wb"])
    is_separate_set = (
        not is_nullish(upper)
        and not is_nullish(bottom)
        and (str(bottom) == "Pants" or is_nullish(waistband))
    )
    is_dress = not is_nullish(upper) and not is_nullish(bottom) and not is_separate_set

    parts: dict[str, dict[str, Any]] = {}

    if not is_nullish(upper):
        parts["upper"] = make_upper_part(design, upper, as_bodice=is_dress)

    if not is_nullish(bottom):
        parts["bottom"] = make_bottom_part(
            design,
            bottom,
            bottom_type(bottom),
            body,
        )

    if is_dress:
        sample_prompt = (
            f"A one-piece dress with {part_with_article(parts['upper'])}, "
            f"joined to {part_with_article(parts['bottom'])}"
        )
    elif "upper" in parts and "bottom" in parts:
        sample_prompt = compose_two_piece_prompt(
            part_with_article(parts["upper"]),
            part_with_article(parts["bottom"]),
            "worn with",
        )
    elif "upper" in parts:
        sample_prompt = compose_single_piece_prompt(
            part_with_article(parts["upper"]),
        )
    elif "bottom" in parts:
        sample_prompt = compose_single_piece_prompt(
            part_with_article(parts["bottom"]),
        )
    else:
        sample_prompt = "a garment"

    if not is_nullish(waistband):
        sample_prompt += f", finished with a {clean_name(waistband)}"

    sample_prompt = sample_prompt.rstrip(".") + "."
    for part in parts.values():
        part["part_prompt"] = part["part_prompt"].rstrip(".") + "."

    whole_part_type = "garment"
    part_values = list(parts.values())

    if len(part_values) == 1:
        whole_part_type = part_values[0]["part_type"]
    elif len(part_values) > 1:
        whole_part_type = "dress"

    parts["whole"] = {
        "part_type": whole_part_type,
        "part_prompt": sample_prompt,
    }

    output_parts: dict[str, dict[str, Any]] = {}

    if is_separate_set and "upper" in parts and "bottom" in parts:
        output_parts["upper"] = parts["upper"]
        output_parts["bottom"] = parts["bottom"]
    else:
        output_parts["whole"] = parts["whole"]

    return {
        "sample_prompt": sample_prompt,
        "body_prompt": make_body_prompt(body),
        "parts": output_parts,
    }


def find_yaml_files(root: Path, yaml_name: str) -> list[Path]:
    if root.stem != "random_body":
        root = root / "random_body"
    return sorted(
        path
        for path in root.glob(f"rand_*/*_{yaml_name}")
        if path.is_file() and path.name == f"{path.parent.name}_{yaml_name}"
    )


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    if not root.is_dir():
        raise NotADirectoryError(f"Prompt root is not a directory: {root}")

    logging.basicConfig(
        filename=args.log, filemode="w", level=logging.INFO, format="%(message)s"
    )
    logger = logging.getLogger(__name__)

    yaml_files = find_yaml_files(root, "design_params.yaml")
    if not yaml_files:
        raise FileNotFoundError(f"No design parameter YAML files found under: {root}")

    counts: dict[str, int] = {}

    for yaml_path in yaml_files:
        gcd_id = yaml_path.parent.name
        sample_dir = yaml_path.parent
        prompt_json = parse_design_yaml(yaml_path)
        out_path = sample_dir / f"{gcd_id}_prompts.json"
        out_path.write_text(
            json.dumps(prompt_json, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        split_status = (
            "split_upper_bottom" if "upper" in prompt_json["parts"] else "whole"
        )
        counts[split_status] = counts.get(split_status, 0) + 1
        logger.info("%s: %s -> %s", gcd_id, split_status, out_path)

    logger.info("parsed YAML files: %d", len(yaml_files))
    logger.info("wrote prompt JSON files: %d", len(yaml_files))
    logger.info("split_status_counts: %s", counts)


if __name__ == "__main__":
    main()
