#!/usr/bin/env python3
"""Collect selected cardiovascular SPLs from the official DailyMed REST API."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import requests
from lxml import etree


API_BASE = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
USER_AGENT = "CardioGuideIndia-DailyMed-collector/1.0"
PAGE_SIZE = 100
DEFAULT_CANDIDATE_LIMIT = 8
DEFAULT_DELAY = 0.5
DEFAULT_TIMEOUT = 30.0
DEFAULT_RETRIES = 4

DRUGS: tuple[dict[str, Any], ...] = (
    {"name": "Warfarin", "search": "warfarin", "components": (("warfarin",),)},
    {"name": "Apixaban", "search": "apixaban", "components": (("apixaban",),)},
    {"name": "Rivaroxaban", "search": "rivaroxaban", "components": (("rivaroxaban",),)},
    {"name": "Dabigatran", "search": "dabigatran", "components": (("dabigatran",),)},
    {"name": "Clopidogrel", "search": "clopidogrel", "components": (("clopidogrel",),)},
    {
        "name": "Aspirin",
        "search": "aspirin",
        "components": (("aspirin", "acetylsalicylic acid"),),
    },
    {"name": "Atorvastatin", "search": "atorvastatin", "components": (("atorvastatin",),)},
    {"name": "Simvastatin", "search": "simvastatin", "components": (("simvastatin",),)},
    {"name": "Rosuvastatin", "search": "rosuvastatin", "components": (("rosuvastatin",),)},
    {"name": "Amiodarone", "search": "amiodarone", "components": (("amiodarone",),)},
    {"name": "Digoxin", "search": "digoxin", "components": (("digoxin",),)},
    {
        "name": "Spironolactone",
        "search": "spironolactone",
        "components": (("spironolactone",),),
    },
    {
        "name": "Sacubitril/valsartan",
        "search": "sacubitril valsartan",
        "components": (("sacubitril",), ("valsartan",)),
    },
    {"name": "Lisinopril", "search": "lisinopril", "components": (("lisinopril",),)},
    {"name": "Amlodipine", "search": "amlodipine", "components": (("amlodipine",),)},
)

TARGET_SECTION_CODES = {
    "34084-4": "Drug interactions",
    "43685-7": "Warnings and precautions",
    "42229-5": "Patient counselling information",
    "34068-7": "Administration instructions",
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
BLOCK_TAGS = {"paragraph", "item", "caption", "title", "td", "th", "content"}


class DailyMedError(Exception):
    """Raised when a DailyMed API operation cannot be completed."""


class DailyMedClient:
    def __init__(
        self,
        delay: float,
        timeout: float,
        retries: int,
    ) -> None:
        self.delay = delay
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json, application/xml"})
        self.last_request_at = 0.0
        self.failed_requests = 0

    def _wait_for_rate_limit(self) -> None:
        elapsed = time.monotonic() - self.last_request_at
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)

    @staticmethod
    def _retry_after_seconds(value: str | None) -> float | None:
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                retry_time = parsedate_to_datetime(value)
            except (TypeError, ValueError, OverflowError):
                return None
            if retry_time.tzinfo is None:
                retry_time = retry_time.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_time - datetime.now(timezone.utc)).total_seconds())

    def get(self, url: str, params: dict[str, Any] | None = None) -> requests.Response:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            self._wait_for_rate_limit()
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                self.last_request_at = time.monotonic()
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt < self.retries:
                        wait_seconds = self._retry_after_seconds(response.headers.get("Retry-After"))
                        if wait_seconds is None:
                            wait_seconds = min(2**attempt + random.uniform(0, 0.5), 60.0)
                        logging.warning(
                            "DailyMed returned HTTP %s; retrying in %.1f seconds (attempt %s/%s)",
                            response.status_code,
                            wait_seconds,
                            attempt + 1,
                            self.retries,
                        )
                        time.sleep(wait_seconds)
                        continue
                response.raise_for_status()
                return response
            except requests.RequestException as exc:
                last_error = exc
                if attempt < self.retries:
                    wait_seconds = min(2**attempt + random.uniform(0, 0.5), 60.0)
                    logging.warning(
                        "DailyMed request failed (%s); retrying in %.1f seconds (attempt %s/%s)",
                        exc,
                        wait_seconds,
                        attempt + 1,
                        self.retries,
                    )
                    time.sleep(wait_seconds)
                    continue
                break

        self.failed_requests += 1
        raise DailyMedError(f"DailyMed request failed after retries: {last_error or 'HTTP error'}")

    def search(self, drug: dict[str, Any]) -> list[dict[str, Any]]:
        url = f"{API_BASE}/spls.json"
        results: list[dict[str, Any]] = []
        seen_setids: set[str] = set()
        page = 1
        total_pages: int | None = None

        while total_pages is None or page <= total_pages:
            response = self.get(
                url,
                params={
                    "drug_name": drug["search"],
                    "name_type": "generic",
                    "pagesize": PAGE_SIZE,
                    "page": page,
                },
            )
            try:
                payload = response.json()
            except ValueError as exc:
                self.failed_requests += 1
                raise DailyMedError(f"DailyMed returned invalid JSON for {drug['name']} page {page}") from exc

            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                self.failed_requests += 1
                raise DailyMedError(f"Unexpected DailyMed search response for {drug['name']} page {page}")

            for record in payload["data"]:
                if not isinstance(record, dict):
                    continue
                setid = str(record.get("setid", "")).strip()
                if setid and setid not in seen_setids:
                    seen_setids.add(setid)
                    results.append(record)

            metadata = payload.get("metadata")
            if isinstance(metadata, dict):
                try:
                    total_pages = int(metadata.get("total_pages", page))
                except (TypeError, ValueError):
                    total_pages = page
            else:
                total_pages = page
            page += 1

        return results

    def fetch_spl(self, setid: str) -> tuple[bytes, dict[str, str]]:
        response = self.get(f"{API_BASE}/spls/{setid}.xml")
        return response.content, {
            key.lower(): value for key, value in response.headers.items()
        }


def normalize_tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.casefold())


def has_phrase(text: str, phrase: str) -> bool:
    text_tokens = normalize_tokens(text)
    phrase_tokens = normalize_tokens(phrase)
    if not phrase_tokens or len(phrase_tokens) > len(text_tokens):
        return False
    return any(
        text_tokens[index : index + len(phrase_tokens)] == phrase_tokens
        for index in range(len(text_tokens) - len(phrase_tokens) + 1)
    )


def title_matches_drug(title: str, drug: dict[str, Any]) -> bool:
    return all(
        any(has_phrase(title, alias) for alias in aliases)
        for aliases in drug["components"]
    )


def parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    clean = value.strip()
    for pattern in ("%b %d, %Y", "%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(clean, pattern)
        except ValueError:
            continue
    return None


def result_status(record: dict[str, Any], headers: dict[str, str] | None = None) -> str:
    status_values: list[str] = []
    for key in ("status", "label_status", "spl_status"):
        value = record.get(key)
        if value:
            status_values.append(str(value))
    for key in ("x-dailymed-label-status", "x-label-status"):
        value = (headers or {}).get(key)
        if value:
            status_values.append(value)
    for value in status_values:
        normalized = value.casefold()
        if "archived" in normalized or "inactive" in normalized:
            return "archived"
        if "active" in normalized:
            return "active"
    return "unknown_not_returned_by_api"


def local_name(element: etree._Element) -> str:
    return etree.QName(element).localname.casefold()


def collect_xml_text(element: etree._Element, include_nested_sections: bool = False) -> str:
    lines: list[str] = []
    seen: set[str] = set()

    def visit(node: etree._Element, is_root: bool = False) -> None:
        if not include_nested_sections and not is_root and local_name(node) == "section":
            return
        if local_name(node) in BLOCK_TAGS:
            text = " ".join(" ".join(node.itertext()).split())
            if text and text not in seen:
                lines.append(text)
                seen.add(text)
            return
        for child in node:
            visit(child)

    visit(element, is_root=True)
    if not lines:
        return " ".join(" ".join(element.itertext()).split())
    return "\n".join(lines)


def section_title(section: etree._Element) -> str:
    for child in section:
        if local_name(child) == "title":
            return " ".join(" ".join(child.itertext()).split())
    return ""


def classify_section(section: etree._Element, title: str) -> str | None:
    code = ""
    for child in section:
        if local_name(child) == "code":
            code = child.get("code", "")
            break
    lowered = title.casefold()
    if "drug interaction" in lowered or lowered == "interactions":
        return "Drug interactions"
    if "warning" in lowered or "precaution" in lowered:
        return "Warnings and precautions"
    if "patient counseling" in lowered or "patient counselling" in lowered:
        return "Patient counselling information"
    if (
        "dosage and administration" in lowered
        or "administration instructions" in lowered
        or "directions for use" in lowered
    ):
        return "Administration instructions"
    if not lowered and code in TARGET_SECTION_CODES:
        return TARGET_SECTION_CODES[code]
    return None


def parse_spl(xml_bytes: bytes) -> dict[str, Any]:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
    root = etree.fromstring(xml_bytes, parser=parser)
    setid_node = root.find("{urn:hl7-org:v3}setId")
    root_id = setid_node.get("root", "") if setid_node is not None else ""

    revision_date = None
    effective_time = root.find("{urn:hl7-org:v3}effectiveTime")
    if effective_time is not None:
        revision_date = effective_time.get("value")

    product_names = [
        " ".join(" ".join(node.itertext()).split())
        for node in root.xpath(".//*[local-name()='manufacturedProduct']/*[local-name()='name']")
    ]
    product_name = next((name for name in product_names if name), "")

    active_ingredients: list[str] = []
    for node in root.xpath(
        ".//*[local-name()='ingredient' and @classCode='ACTIB']"
        "//*[local-name()='ingredientSubstance']/*[local-name()='name']"
    ):
        name = " ".join(" ".join(node.itertext()).split())
        if name and name.casefold() not in {item.casefold() for item in active_ingredients}:
            active_ingredients.append(name)
    active_moieties: list[str] = []
    for node in root.xpath(".//*[local-name()='activeMoiety']/*[local-name()='name']"):
        name = " ".join(" ".join(node.itertext()).split())
        if name and name.casefold() not in {item.casefold() for item in active_moieties}:
            active_moieties.append(name)
    if not active_ingredients:
        active_ingredients.extend(active_moieties)
    if not active_ingredients:
        for node in root.xpath(".//*[local-name()='genericMedicine']/*[local-name()='name']"):
            name = " ".join(" ".join(node.itertext()).split())
            if name and name.casefold() not in {item.casefold() for item in active_ingredients}:
                active_ingredients.append(name)

    sections: list[dict[str, str]] = []
    sections_by_key: dict[tuple[str, str], dict[str, str]] = {}
    food_mentions: list[dict[str, str]] = []
    for section in root.xpath(".//*[local-name()='section']"):
        title = section_title(section)
        code = ""
        for child in section:
            if local_name(child) == "code":
                code = child.get("code", "")
                break
        category = classify_section(section, title)
        has_matching_ancestor = category is not None and any(
            local_name(ancestor) == "section"
            and classify_section(ancestor, section_title(ancestor)) == category
            for ancestor in section.iterancestors()
        )
        text = collect_xml_text(section, include_nested_sections=category is not None)
        if category and not has_matching_ancestor and text:
            section_record = {"category": category, "title": title or category, "code": code, "text": text}
            key = (category, (title or category).casefold())
            existing = sections_by_key.get(key)
            if existing is None:
                sections.append(section_record)
                sections_by_key[key] = section_record
            elif text not in existing["text"].split("\n\n"):
                existing["text"] = f"{existing['text']}\n\n{text}"

        for line in collect_xml_text(section).splitlines():
            lowered = line.casefold()
            terms = [term for term in FOOD_TERMS if re.search(rf"\b{re.escape(term)}\b", lowered)]
            if terms:
                mention = {
                    "section_title": title or "Untitled section",
                    "explicit_terms": ", ".join(terms),
                    "text": line,
                }
                if mention not in food_mentions:
                    food_mentions.append(mention)

    return {
        "setid": root_id,
        "product_name": product_name,
        "active_ingredients": active_ingredients,
        "active_moieties": active_moieties,
        "revision_date": revision_date,
        "sections": sections,
        "food_mentions": food_mentions,
    }


def components_match(ingredients: list[str], drug: dict[str, Any]) -> bool:
    return all(
        any(
            has_phrase(ingredient, alias)
            for ingredient in ingredients
            for alias in aliases
        )
        for aliases in drug["components"]
    )


def safe_slug(value: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", value.casefold())).strip("-")


def candidate_summary(
    record: dict[str, Any],
    parsed: dict[str, Any] | None,
    status: str,
    ingredient_match: bool | None,
) -> dict[str, Any]:
    return {
        "set_id": record.get("setid"),
        "product_title": record.get("title"),
        "product_name": parsed.get("product_name") if parsed else None,
        "published_date": record.get("published_date"),
        "label_status": status,
        "active_ingredients": parsed.get("active_ingredients", []) if parsed else [],
        "ingredient_match": ingredient_match,
    }


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def read_cached_xml(raw_dir: Path, setid: str) -> bytes | None:
    for path in raw_dir.glob(f"*__{setid}.xml"):
        return path.read_bytes()
    return None


def write_label_files(
    output_dir: Path,
    drug: dict[str, Any],
    record: dict[str, Any],
    parsed: dict[str, Any],
    status: str,
    review_flags: list[str],
    candidates: list[dict[str, Any]],
    matching_candidate_count: int,
) -> list[Path]:
    setid = str(record["setid"])
    slug = safe_slug(drug["name"])
    stem = f"{slug}__{setid}"
    raw_path = output_dir / "cardio_labels" / "raw_xml" / f"{stem}.xml"
    text_path = output_dir / "cardio_labels" / "extracted_text" / f"{stem}.txt"
    metadata_path = output_dir / "cardio_labels" / "metadata" / f"{stem}.json"

    raw_path.write_bytes(record["_xml_bytes"])
    text_lines = [
        f"Generic drug name: {drug['name']}",
        f"Product name: {parsed['product_name'] or record.get('title', 'Unknown')}",
        f"Original SPL Set ID: {setid}",
        f"Source URL: {API_BASE}/spls/{setid}.xml",
        f"Selection status: {'selected_needs_review' if review_flags else 'selected'}",
        "",
        "Research/prototype source extraction only. This content is not clinically validated,",
        "is not medical advice, and must not be used to guide patient care.",
        "Food/beverage excerpts below are verbatim label text, not classified interactions.",
        "",
    ]
    if parsed["sections"]:
        for section in parsed["sections"]:
            text_lines.extend(
                [
                    f"## {section['title']} [{section['category']}]",
                    section["text"],
                    "",
                ]
            )
    else:
        text_lines.extend(["No targeted section was identified in this SPL.", ""])

    text_lines.append("## Explicit food and beverage mentions (unclassified)")
    if parsed["food_mentions"]:
        for mention in parsed["food_mentions"]:
            text_lines.append(
                f"[{mention['section_title']}; terms: {mention['explicit_terms']}] "
                f"{mention['text']}"
            )
    else:
        text_lines.append("No explicit food/beverage terms were detected in section text.")
    text_lines.append("")
    text_path.write_text("\n".join(text_lines), encoding="utf-8")

    metadata = {
        "generic_drug_name": drug["name"],
        "product_name": parsed["product_name"] or record.get("title"),
        "set_id": setid,
        "source_url": f"{API_BASE}/spls/{setid}.xml",
        "download_date": datetime.now(timezone.utc).date().isoformat(),
        "section_titles": [section["title"] for section in parsed["sections"]],
        "sections": [
            {"category": section["category"], "title": section["title"], "code": section["code"]}
            for section in parsed["sections"]
        ],
        "label_revision_date": parsed["revision_date"],
        "api_published_date": record.get("published_date"),
        "label_status": status,
        "selection_status": "selected_needs_review" if review_flags else "selected",
        "review_flags": review_flags,
        "active_ingredients": parsed["active_ingredients"],
        "active_moieties": parsed["active_moieties"],
        "explicit_food_beverage_mentions": parsed["food_mentions"],
        "selection_method": (
            "Paginated generic-name search; compared product titles, SPL active ingredients, "
            "available label status, and publication date. Latest matching candidate selected "
            "deterministically; see review flags and candidate list."
        ),
        "matching_candidate_count": matching_candidate_count,
        "candidates_reviewed": candidates,
        "extraction_notice": (
            "Verbatim source extraction for research/prototype use. Not clinically validated; "
            "not medical advice. Food/beverage mentions are not classified as interactions."
        ),
        "files": {
            "raw_xml": str(raw_path.relative_to(output_dir)),
            "extracted_text": str(text_path.relative_to(output_dir)),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return [raw_path, text_path, metadata_path]


def collect(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    raw_dir = output_dir / "cardio_labels" / "raw_xml"
    extracted_dir = output_dir / "cardio_labels" / "extracted_text"
    metadata_dir = output_dir / "cardio_labels" / "metadata"
    for directory in (raw_dir, extracted_dir, metadata_dir, output_dir / "logs"):
        directory.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir / "logs" / "collect_dailymed.log")

    client = DailyMedClient(args.delay, args.timeout, args.retries)
    fetched_xml: dict[str, tuple[bytes, dict[str, str]]] = {}
    saved_setids: set[str] = set()
    saved_files: list[str] = []
    ambiguous_count = 0
    downloaded_count = 0

    for drug in DRUGS:
        logging.info("Searching DailyMed for %s", drug["name"])
        try:
            search_results = client.search(drug)
        except DailyMedError as exc:
            logging.error("Search failed for %s: %s", drug["name"], exc)
            continue

        if not search_results:
            logging.warning("No DailyMed results found for %s", drug["name"])
            continue

        title_matches = [
            result for result in search_results
            if title_matches_drug(str(result.get("title", "")), drug)
        ]
        pool = title_matches if title_matches else search_results

        def recency_key(record: dict[str, Any]) -> float:
            parsed_date = parse_date(str(record.get("published_date", "")))
            return parsed_date.timestamp() if parsed_date else 0.0

        candidates_to_check = sorted(pool, key=recency_key, reverse=True)[: args.candidate_limit]
        candidate_details: list[dict[str, Any]] = []
        eligible: list[tuple[dict[str, Any], dict[str, Any], str, float]] = []

        for record in candidates_to_check:
            setid = str(record.get("setid", "")).strip()
            if not setid:
                continue
            if setid in fetched_xml:
                xml_bytes, headers = fetched_xml[setid]
            else:
                xml_bytes = read_cached_xml(raw_dir, setid)
                headers: dict[str, str] = {}
                if xml_bytes is None:
                    try:
                        xml_bytes, headers = client.fetch_spl(setid)
                    except DailyMedError as exc:
                        logging.error("SPL retrieval failed for %s (%s): %s", drug["name"], setid, exc)
                        candidate_details.append(
                            candidate_summary(record, None, "unknown_not_returned_by_api", None)
                        )
                        continue
                fetched_xml[setid] = (xml_bytes, headers)

            try:
                parsed = parse_spl(xml_bytes)
            except (etree.XMLSyntaxError, ValueError) as exc:
                logging.error("Could not parse SPL %s for %s: %s", setid, drug["name"], exc)
                candidate_details.append(
                    candidate_summary(record, None, result_status(record, headers), None)
                )
                continue

            api_status = result_status(record, headers)
            matches = components_match(parsed["active_ingredients"], drug)
            candidate_details.append(candidate_summary(record, parsed, api_status, matches))
            if not matches or (parsed["setid"] and parsed["setid"].casefold() != setid.casefold()):
                continue

            status_score = 2 if api_status == "active" else 1 if api_status.startswith("unknown") else 0
            product_score = 1 if title_matches_drug(
                parsed["product_name"] or str(record.get("title", "")), drug
            ) else 0
            date = parse_date(str(record.get("published_date", "")))
            recency_score = date.timestamp() if date else 0.0
            eligible.append((record, parsed, api_status, status_score * 10 + product_score + recency_score / 1e12))

        if not eligible:
            logging.warning("No candidate had a verifiable active-ingredient match for %s", drug["name"])
            continue

        eligible.sort(key=lambda item: item[3], reverse=True)
        selected_record, selected_parsed, selected_status, _ = eligible[0]
        review_flags: list[str] = []
        if selected_status == "archived":
            review_flags.append("The selected SPL status was reported as archived.")
        if selected_status.startswith("unknown"):
            review_flags.append(
                "DailyMed search/XML response did not confirm active versus archived label status."
            )
        if len(eligible) > 1:
            review_flags.append(
                f"{len(eligible)} ingredient-matched label candidates were found; "
                "product/manufacturer choice requires manual review."
            )
        if not title_matches:
            review_flags.append(
                "No search-result product title fully matched the requested active ingredient name."
            )
        if len(pool) > len(candidates_to_check):
            review_flags.append(
                f"Only the top {len(candidates_to_check)} of {len(pool)} title-relevant candidates "
                "were inspected; run with a higher --candidate-limit for broader review."
            )
        selection_needs_review = bool(review_flags)
        if not selected_parsed["sections"]:
            review_flags.append("No targeted label sections were extracted; inspect the raw XML.")
        if not selected_parsed["food_mentions"]:
            review_flags.append("No explicit food/beverage mentions were detected; this is not proof none exist.")

        if selection_needs_review:
            ambiguous_count += 1
        selected_id = str(selected_record["setid"])
        selected_record = dict(selected_record)
        selected_record["_xml_bytes"] = fetched_xml[selected_id][0]
        output_files = write_label_files(
            output_dir,
            drug,
            selected_record,
            selected_parsed,
            selected_status,
            review_flags,
            candidate_details,
            len(eligible),
        )
        saved_files.extend(str(path.relative_to(output_dir)) for path in output_files)
        if selected_id not in saved_setids:
            downloaded_count += 1
            saved_setids.add(selected_id)
        logging.info(
            "Selected %s for %s (status=%s; ingredient-matched candidates=%s; review=%s)",
            selected_id,
            drug["name"],
            selected_status,
            len(eligible),
            bool(review_flags),
        )

    logging.info("Collection summary")
    logging.info("Drugs searched: %s", len(DRUGS))
    logging.info("Labels downloaded/selected: %s", downloaded_count)
    logging.info("Failed requests: %s", client.failed_requests)
    logging.info("Ambiguous selections requiring manual review: %s", ambiguous_count)
    logging.info("Files saved:")
    for file_path in saved_files:
        logging.info("  %s", file_path)
    if not saved_files:
        logging.info("  (none)")
    print("\nCollection summary")
    print(f"Drugs searched: {len(DRUGS)}")
    print(f"Labels downloaded/selected: {downloaded_count}")
    print(f"Failed requests: {client.failed_requests}")
    print(f"Ambiguous selections requiring manual review: {ambiguous_count}")
    print("Files saved:")
    for file_path in saved_files:
        print(f"  {file_path}")
    if not saved_files:
        print("  (none)")
    return 0 if client.failed_requests == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search DailyMed individually and save selected cardiovascular SPL XML labels."
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent),
        help="Root folder for cardio_labels/ and logs/ (default: script folder).",
    )
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=DEFAULT_CANDIDATE_LIMIT,
        help="Maximum recent title-relevant SPL candidates to inspect per drug (default: 8).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        help="Minimum seconds between API requests (default: 0.5).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="Per-request timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help="Retries after transient errors, 429, and 5xx responses (default: 4).",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.candidate_limit < 1:
        parser.error("--candidate-limit must be at least 1")
    if args.delay < 0:
        parser.error("--delay cannot be negative")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.retries < 0:
        parser.error("--retries cannot be negative")
    try:
        return collect(args)
    except OSError as exc:
        logging.exception("Could not write collection output: %s", exc)
        print(f"Could not write collection output: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
