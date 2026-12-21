"""Turn collected DailyMed SPL XML labels into source-attributed text chunks."""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from lxml import etree


PROJECT_FOLDER = Path(__file__).resolve().parent
LABEL_FOLDER = PROJECT_FOLDER / "cardio_labels"
RAW_XML_FOLDER = LABEL_FOLDER / "raw_xml"
METADATA_FOLDER = LABEL_FOLDER / "metadata"
OUTPUT_FILE = PROJECT_FOLDER / "dailymed_chunks.jsonl"

TARGET_WORDS = 400
MAX_WORDS = 500
MIN_WORDS = 300

DRUGS = (
    "Warfarin",
    "Apixaban",
    "Rivaroxaban",
    "Dabigatran",
    "Clopidogrel",
    "Aspirin",
    "Atorvastatin",
    "Simvastatin",
    "Rosuvastatin",
    "Amiodarone",
    "Digoxin",
    "Spironolactone",
    "Sacubitril/valsartan",
    "Lisinopril",
    "Amlodipine",
)

SECTION_CODES = {
    "34084-4": "Drug interactions",
    "43685-7": "Warnings and precautions",
    "34068-7": "Administration instructions",
    "42229-5": "Patient counseling information",
    "34070-3": "Contraindications",
    "43678-2": "Clinical pharmacology",
}
FOOD_TERMS = (
    "food",
    "foods",
    "meal",
    "meals",
    "grapefruit",
    "vitamin k",
    "diet",
    "dietary",
    "enteral",
    "feeding",
    "juice",
    "alcohol",
    "fasting",
)
BLOCK_TAGS = {"paragraph", "item", "caption", "td", "th", "content"}
WORD_PATTERN = re.compile(r"\S+")
SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9“"(\[])')


def word_count(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def local_name(element: etree._Element) -> str:
    return etree.QName(element).localname.casefold()


def direct_child_text(element: etree._Element, child_name: str) -> str:
    for child in element:
        if local_name(child) == child_name:
            return " ".join(" ".join(child.itertext()).split())
    return ""


def section_code(element: etree._Element) -> str:
    for child in element:
        if local_name(child) == "code":
            return child.get("code", "")
    return ""


def classify_section(title: str, code: str, text: str) -> str | None:
    normalized_title = title.casefold()
    if "interact" in normalized_title:
        return "Drug interactions"
    if "warning" in normalized_title or "precaution" in normalized_title:
        return "Warnings and precautions"
    if "contraindicat" in normalized_title:
        return "Contraindications"
    if "patient counseling" in normalized_title or "patient counselling" in normalized_title:
        return "Patient counseling information"
    if any(term in normalized_title for term in ("dosage", "administration", "directions for use")):
        return "Administration instructions"
    if "clinical pharmacology" in normalized_title or "pharmacokinetic" in normalized_title:
        return "Clinical pharmacology"
    if code in SECTION_CODES:
        return SECTION_CODES[code]
    if any(re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE) for term in FOOD_TERMS):
        return "Section with explicit food/beverage mention (unclassified)"
    return None


def element_text(element: etree._Element) -> str:
    blocks: list[str] = []
    seen: set[str] = set()

    def visit(node: etree._Element, root: bool = False) -> None:
        if not root and local_name(node) == "section":
            return
        if local_name(node) in BLOCK_TAGS:
            value = " ".join(" ".join(node.itertext()).split())
            if value and value not in seen:
                blocks.append(value)
                seen.add(value)
            return
        for child in node:
            visit(child)

    visit(element, root=True)
    if blocks:
        return "\n\n".join(blocks)
    return " ".join(" ".join(element.itertext()).split())


def split_long_paragraph(text: str) -> list[str]:
    sentences = [sentence.strip() for sentence in SENTENCE_BREAK.split(text) if sentence.strip()]
    if not sentences:
        sentences = [text]

    pieces: list[str] = []
    current: list[str] = []
    current_words = 0
    for sentence in sentences:
        sentence_words = sentence.split()
        if len(sentence_words) > MAX_WORDS:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_words = 0
            for start in range(0, len(sentence_words), MAX_WORDS):
                pieces.append(" ".join(sentence_words[start : start + MAX_WORDS]))
        elif current and current_words + len(sentence_words) > MAX_WORDS:
            pieces.append(" ".join(current))
            current = [sentence]
            current_words = len(sentence_words)
        else:
            current.append(sentence)
            current_words += len(sentence_words)
    if current:
        pieces.append(" ".join(current))
    return pieces


def make_text_chunks(text: str) -> list[str]:
    paragraphs = [" ".join(part.split()) for part in text.split("\n\n") if part.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        if word_count(paragraph) > MAX_WORDS:
            units.extend(split_long_paragraph(paragraph))
        else:
            units.append(paragraph)

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for unit in units:
        unit_words = word_count(unit)
        if current and current_words + unit_words > TARGET_WORDS and current_words >= MIN_WORDS:
            chunks.append("\n\n".join(current))
            current = []
            current_words = 0
        elif (
            current
            and current_words + unit_words > MAX_WORDS
            and current_words >= MIN_WORDS
        ):
            chunks.append("\n\n".join(current))
            current = []
            current_words = 0
        elif current and current_words + unit_words > MAX_WORDS + 100:
            chunks.append("\n\n".join(current))
            current = []
            current_words = 0
        current.append(unit)
        current_words += unit_words

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def load_metadata() -> tuple[dict[str, dict[str, Any]], list[str]]:
    metadata_by_setid: dict[str, dict[str, Any]] = {}
    issues: list[str] = []
    if not METADATA_FOLDER.is_dir():
        return metadata_by_setid, [f"Metadata folder not found: {METADATA_FOLDER}"]

    for path in sorted(METADATA_FOLDER.glob("*.json")):
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            issues.append(f"Could not read metadata {path.name}: {error}")
            continue
        if not isinstance(metadata, dict) or not metadata.get("set_id"):
            issues.append(f"Metadata {path.name} is missing set_id.")
            continue
        setid = str(metadata["set_id"]).strip()
        normalized_setid = setid.casefold()
        if normalized_setid in metadata_by_setid:
            issues.append(f"Duplicate metadata for Set ID {setid}.")
        else:
            metadata_by_setid[normalized_setid] = metadata
    return metadata_by_setid, issues


def ingredients_from_xml(root: etree._Element) -> list[str]:
    ingredients: list[str] = []
    nodes = root.xpath(
        ".//*[local-name()='ingredient' and @classCode='ACTIB']"
        "//*[local-name()='ingredientSubstance']/*[local-name()='name']"
    )
    if not nodes:
        nodes = root.xpath(".//*[local-name()='activeMoiety']/*[local-name()='name']")
    for node in nodes:
        name = " ".join(" ".join(node.itertext()).split())
        if name and name.casefold() not in {item.casefold() for item in ingredients}:
            ingredients.append(name)
    return ingredients


def drug_matches(generic_name: str, ingredients: list[str]) -> bool:
    normalized = [ingredient.casefold() for ingredient in ingredients]
    if generic_name == "Sacubitril/valsartan":
        return any("sacubitril" in ingredient for ingredient in normalized) and any(
            "valsartan" in ingredient for ingredient in normalized
        )
    aliases = {
        "Aspirin": ("aspirin", "acetylsalicylic acid"),
        "Warfarin": ("warfarin",),
    }
    terms = aliases.get(generic_name, (generic_name.casefold(),))
    return any(term in ingredient for term in terms for ingredient in normalized)


def metadata_for_label(
    metadata: dict[str, Any], setid: str, xml_ingredients: list[str]
) -> tuple[str, str, str, str, str, list[str]]:
    generic_name = str(metadata.get("generic_drug_name", "")).strip()
    product_name = str(metadata.get("product_name") or "").strip()
    label_status = str(metadata.get("label_status") or "unknown_not_returned_by_api")
    source_url = str(metadata.get("source_url") or "").strip()
    review_flags = metadata.get("review_flags", [])
    if not isinstance(review_flags, list):
        review_flags = [str(review_flags)]
    review_flags = [str(flag) for flag in review_flags if str(flag).strip()]
    if not generic_name:
        possible_matches = [
            medication for medication in DRUGS if drug_matches(medication, xml_ingredients)
        ]
        if len(possible_matches) == 1:
            generic_name = possible_matches[0]
            review_flags.append(
                "Generic drug name inferred from XML active ingredients because metadata was missing."
            )
        elif len(possible_matches) > 1:
            review_flags.append(
                "XML ingredients match multiple configured medications; manual identity review required."
            )
        else:
            review_flags.append(
                "Generic drug name is missing and could not be matched from XML active ingredients."
            )
    if not metadata:
        review_flags.append("Metadata record is missing; verify product selection manually.")

    if label_status.casefold() in {"unknown", "unknown_not_returned_by_api", "not confirmed", ""}:
        label_status = "unknown_not_returned_by_api"
        status_uncertainty = "Label status was not confirmed in existing metadata."
    else:
        status_uncertainty = ""

    if not source_url:
        source_url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"

    if generic_name == "Sacubitril/valsartan" and not drug_matches(generic_name, xml_ingredients):
        review_flags.append("Combination label does not verify both sacubitril and valsartan.")
    if generic_name == "Lisinopril" and any(
        "hydrochlorothiazide" in ingredient.casefold() for ingredient in xml_ingredients
    ):
        review_flags.append(
            "Selected product is a lisinopril + hydrochlorothiazide combination, "
            "not a standalone lisinopril label."
        )
    if metadata.get("selection_status") == "selected_needs_review" and not review_flags:
        review_flags.append("Collector marked this label for manual review.")
    if status_uncertainty:
        review_flags.insert(0, status_uncertainty)
    return generic_name, product_name, label_status, status_uncertainty, source_url, review_flags


def extract_label(
    xml_path: Path, metadata: dict[str, Any] | None
) -> tuple[list[dict[str, str]], dict[str, Any], str]:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
    root = etree.parse(str(xml_path), parser).getroot()
    setid_node = root.find("{urn:hl7-org:v3}setId")
    setid = setid_node.get("root", "").strip() if setid_node is not None else ""
    if not setid:
        raise ValueError("SPL XML has no Set ID.")
    if metadata and str(metadata.get("set_id", "")).casefold() != setid.casefold():
        raise ValueError("XML Set ID does not match metadata Set ID.")

    ingredients = ingredients_from_xml(root)
    metadata = metadata or {}
    (
        generic_name,
        product_name,
        label_status,
        status_uncertainty,
        source_url,
        review_flags,
    ) = metadata_for_label(
        metadata, setid, ingredients
    )
    official_url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"
    if source_url.rstrip("/").casefold() != official_url.casefold():
        review_flags.append("Metadata source URL differs from the official Set ID XML endpoint.")

    if not product_name:
        product_node = root.xpath(
            ".//*[local-name()='manufacturedProduct']/*[local-name()='name']"
        )
        if product_node:
            product_name = " ".join(" ".join(product_node[0].itertext()).split())

    sections: list[dict[str, str]] = []
    section_missing_warning = "No relevant label sections were found."
    for section in root.xpath(".//*[local-name()='section']"):
        title = direct_child_text(section, "title")
        code = section_code(section)
        text = element_text(section)
        category = classify_section(title, code, text)
        if category and text:
            sections.append(
                {
                    "section_heading": title or category,
                    "section_category": category,
                    "text": text,
                }
            )
    if sections:
        section_missing_warning = ""
    label_info = {
        "generic_drug_name": generic_name,
        "product_name": product_name,
        "set_id": setid,
        "active_ingredients": ingredients,
        "label_status": label_status,
        "status_uncertainty": status_uncertainty,
        "source_url": source_url,
        "selection_status": str(metadata.get("selection_status") or "unknown"),
        "review_flags": review_flags,
    }
    return sections, label_info, section_missing_warning


def create_chunks(
    sections: list[dict[str, str]],
    generic_name: str,
    active_ingredients: list[str],
    ingredient_match: bool,
    product_name: str,
    setid: str,
    source_url: str,
    label_status: str,
    status_uncertainty: str,
    selection_status: str,
    review_flags: list[str],
) -> tuple[list[dict[str, Any]], int]:
    chunks: list[dict[str, Any]] = []
    seen_text: set[str] = set()
    duplicate_chunks_skipped = 0
    source_hash = hashlib.sha1(setid.encode("utf-8")).hexdigest()[:10]
    for section_number, section in enumerate(sections, start=1):
        text_chunks = make_text_chunks(section["text"])
        for section_chunk_number, text in enumerate(text_chunks, start=1):
            normalized_text = " ".join(text.split()).casefold()
            if normalized_text in seen_text:
                duplicate_chunks_skipped += 1
                continue
            seen_text.add(normalized_text)
            chunk_id = (
                f"{source_hash}-{section['section_category'].casefold().replace(' ', '-')}"
                f"-{section_number:02d}-{section_chunk_number:03d}"
            )
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "generic_drug_name": generic_name,
                    "active_ingredients": active_ingredients,
                    "ingredient_match": ingredient_match,
                    "product_name": product_name,
                    "section_heading": section["section_heading"],
                    "section_category": section["section_category"],
                    "text": text,
                    "set_id": setid,
                    "source_url": source_url,
                    "label_status": label_status,
                    "status_uncertainty": status_uncertainty,
                    "selection_status": selection_status,
                    "review_flags": review_flags,
                    "word_count": word_count(text),
                }
            )
    return chunks, duplicate_chunks_skipped


def validate_output(
    expected_ingredients: dict[str, list[str]]
) -> list[str]:
    issues: list[str] = []
    chunk_ids: set[str] = set()
    chunk_texts: set[tuple[str, str]] = set()

    try:
        with OUTPUT_FILE.open("r", encoding="utf-8") as output_file:
            for line_number, line in enumerate(output_file, start=1):
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError as error:
                    issues.append(f"Invalid JSON on output line {line_number}: {error}")
                    continue
                if not isinstance(chunk, dict):
                    issues.append(f"Output line {line_number} is not a JSON object.")
                    continue
                required = (
                    "chunk_id", "generic_drug_name", "product_name", "section_heading",
                    "text", "set_id", "source_url", "label_status",
                    "status_uncertainty", "selection_status", "active_ingredients",
                    "ingredient_match", "review_flags", "word_count",
                )
                missing = [field for field in required if field not in chunk]
                if missing:
                    issues.append(f"Output line {line_number} missing fields: {missing}")
                    continue
                if not all(str(chunk[field]).strip() for field in ("chunk_id", "generic_drug_name", "section_heading", "text", "set_id", "source_url")):
                    issues.append(f"Output line {line_number} has empty required metadata or text.")
                if chunk["chunk_id"] in chunk_ids:
                    issues.append(f"Duplicate chunk ID: {chunk['chunk_id']}")
                chunk_ids.add(chunk["chunk_id"])
                text_key = (str(chunk["set_id"]), " ".join(str(chunk["text"]).split()).casefold())
                if text_key in chunk_texts:
                    issues.append(f"Duplicate chunk text for Set ID {chunk['set_id']}.")
                chunk_texts.add(text_key)
                if chunk["generic_drug_name"] not in DRUGS:
                    issues.append(f"Unexpected medication name on output line {line_number}.")
                if chunk["set_id"] not in expected_ingredients:
                    issues.append(f"Unknown Set ID in output: {chunk['set_id']}")
                elif chunk["active_ingredients"] != expected_ingredients[chunk["set_id"]]:
                    issues.append(
                        f"Active ingredients are not preserved for Set ID {chunk['set_id']}."
                    )
                elif chunk["generic_drug_name"] == "Sacubitril/valsartan":
                    ingredients = expected_ingredients[chunk["set_id"]]
                    if not drug_matches("Sacubitril/valsartan", ingredients):
                        issues.append(
                            f"Combination ingredients were not verified for Set ID {chunk['set_id']}."
                        )
                if (
                    chunk["generic_drug_name"] == "Lisinopril"
                    and "hydrochlorothiazide" in str(chunk["product_name"]).casefold()
                ):
                    ingredients = [
                        str(ingredient).casefold()
                        for ingredient in chunk["active_ingredients"]
                    ]
                    combination_flag = any(
                        "hydrochlorothiazide" in flag.casefold()
                        and "not a standalone lisinopril label" in flag.casefold()
                        for flag in chunk["review_flags"]
                    )
                    if not (
                        any("lisinopril" in ingredient for ingredient in ingredients)
                        and any("hydrochlorothiazide" in ingredient for ingredient in ingredients)
                        and combination_flag
                    ):
                        issues.append(
                            f"Lisinopril combination identity is incomplete on output line {line_number}."
                        )
                if not str(chunk["source_url"]).endswith(f"/{chunk['set_id']}.xml"):
                    issues.append(f"Source URL does not preserve Set ID on line {line_number}.")
    except OSError as error:
        issues.append(f"Could not validate output file: {error}")
    return issues


def main() -> int:
    labels_processed = 0
    labels_skipped = 0
    skipped_labels: list[str] = []
    missing_medications: list[str] = []
    missing_sections: list[str] = []
    status_unknown_count = 0
    duplicate_chunks_skipped = 0
    validation_issues: list[str] = []
    chunks: list[dict[str, Any]] = []
    chunks_by_medication: Counter[str] = Counter()
    expected_ingredients: dict[str, list[str]] = {}
    metadata_by_setid, metadata_issues = load_metadata()
    validation_issues.extend(metadata_issues)

    if not RAW_XML_FOLDER.is_dir():
        validation_issues.append(f"Raw XML folder not found: {RAW_XML_FOLDER}")
    xml_files = sorted(RAW_XML_FOLDER.rglob("*.xml")) if RAW_XML_FOLDER.is_dir() else []
    metadata_used: set[str] = set()
    processed_medications: set[str] = set()

    for xml_path in xml_files:
        try:
            parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
            root = etree.parse(str(xml_path), parser).getroot()
            setid_node = root.find("{urn:hl7-org:v3}setId")
            preliminary_setid = setid_node.get("root", "").strip() if setid_node is not None else ""
            normalized_setid = preliminary_setid.casefold()
            metadata = metadata_by_setid.get(normalized_setid)
            if metadata:
                metadata_used.add(normalized_setid)
            sections, label_info, missing_section_warning = extract_label(xml_path, metadata)
            generic_name = label_info["generic_drug_name"]
            product_name = label_info["product_name"]
            setid = label_info["set_id"]
            active_ingredients = label_info["active_ingredients"]
            label_status = label_info["label_status"]
            status_uncertainty = label_info["status_uncertainty"]
            source_url = label_info["source_url"]
            selection_status = label_info["selection_status"]
            review_flags = label_info["review_flags"]
            if not generic_name or generic_name not in DRUGS:
                labels_skipped += 1
                skipped_labels.append(f"{xml_path.name}: missing or unmatched generic medication name")
                continue
            processed_medications.add(generic_name)
            expected_ingredients[setid] = active_ingredients
            ingredient_match = drug_matches(generic_name, active_ingredients)
            if not ingredient_match:
                review_flags.append(
                    f"XML active ingredients did not match expected generic name {generic_name}."
                )
            if generic_name == "Sacubitril/valsartan" and not drug_matches(
                "Sacubitril/valsartan", active_ingredients
            ):
                validation_issues.append(
                    f"Combination ingredient mismatch for {xml_path.name}; both ingredients must match."
                )
            if label_status == "unknown_not_returned_by_api":
                status_unknown_count += 1
            if missing_section_warning:
                missing_sections.append(f"{generic_name} ({setid}): {missing_section_warning}")

            label_chunks, duplicates_skipped = create_chunks(
                sections,
                generic_name,
                active_ingredients,
                ingredient_match,
                product_name,
                setid,
                source_url,
                label_status,
                status_uncertainty,
                selection_status,
                review_flags,
            )
            duplicate_chunks_skipped += duplicates_skipped
            if not label_chunks:
                missing_sections.append(f"{generic_name} ({setid}): no chunks generated.")
            chunks.extend(label_chunks)
            chunks_by_medication[generic_name] += len(label_chunks)
            labels_processed += 1
        except (OSError, etree.XMLSyntaxError, ValueError) as error:
            labels_skipped += 1
            skipped_labels.append(f"{xml_path.name}: {error}")
            validation_issues.append(f"Could not process {xml_path.name}: {error}")

    for setid in sorted(set(metadata_by_setid) - metadata_used):
        validation_issues.append(f"Metadata has no matching raw XML file for Set ID {setid}.")

    for medication in DRUGS:
        if medication not in processed_medications:
            missing_medications.append(medication)

    try:
        with OUTPUT_FILE.open("w", encoding="utf-8", newline="\n") as output_file:
            for chunk in chunks:
                output_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    except OSError as error:
        print(f"Could not write {OUTPUT_FILE}: {error}", file=sys.stderr)
        return 1

    validation_issues.extend(validate_output(expected_ingredients))
    print("DailyMed processing summary")
    print(f"Medications attempted: {len(DRUGS)}")
    print(f"Labels processed: {labels_processed}")
    print(f"Labels skipped or unmatched: {labels_skipped}")
    print(f"Medications missing a collected label: {len(missing_medications)}")
    for medication in missing_medications:
        print(f"  {medication}")
    print(f"Chunks total: {len(chunks)}")
    print(f"Duplicate chunks skipped: {duplicate_chunks_skipped}")
    print("Chunk count per medication:")
    for medication in DRUGS:
        print(f"  {medication}: {chunks_by_medication[medication]}")
    print(f"Unconfirmed label statuses: {status_unknown_count}")
    if missing_medications:
        print(
            "Label statuses unavailable for missing medications: "
            f"{len(missing_medications)}"
        )
    print(f"Labels with missing relevant sections: {len(missing_sections)}")
    if labels_processed == 0:
        print("Relevant sections not assessed: no raw label XML files were available.")
    for missing in missing_sections:
        print(f"  {missing}")
    print(f"Validation issues: {len(validation_issues)}")
    for issue in validation_issues:
        print(f"  WARNING: {issue}")
    if skipped_labels:
        print("Skipped or unmatched labels:")
        for label in skipped_labels:
            print(f"  {label}")
    print(f"Output: {OUTPUT_FILE}")

    if chunks:
        print("\nSample chunks")
        samples = (chunks[0], chunks[len(chunks) // 2], chunks[-1])
        for chunk in samples:
            preview = " ".join(str(chunk["text"]).split())
            print(
                f"\n[{chunk['chunk_id']}] {chunk['generic_drug_name']} | "
                f"{chunk['product_name'] or 'Product name unavailable'} | "
                f"{chunk['section_heading']} | Set ID {chunk['set_id']} | "
                f"{chunk['word_count']} words"
            )
            print(preview[:1000] + ("..." if len(preview) > 1000 else ""))
    return 1 if validation_issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
