"""Bioreactor instruments a run can name, with what a public catalogue says about
driving each one from software.

This is REFERENCE METADATA, not data and not a driver. Kalos sends nothing to any
instrument and has tested none of the routes listed here. A run's instrument is
whatever the caller states; it is never inferred, has no default and changes no
prediction (the model has no instrument term, as it has no vessel term).

Two kinds of field, kept apart:

- Copied from the catalogue, unchanged: `manufacturer`, `model`, `device_type`,
  `software_access`, `hardware_evidence`, `source_url`. Source: the OpenRSI
  Instrument Hall inventory (MIT, see `THIRD_PARTY.md`), snapshot named in
  `CATALOGUE`. Kalos has not checked these claims.
- Kalos's own: `key` (the catalogue id with underscores) and `vessel`, the stage
  of `kalos.twins.vessels` this instrument is filed under. That filing is a
  judgement by Kalos; the catalogue does not make it.
"""
from __future__ import annotations

from typing import Any

from kalos.twins.vessels import VESSEL_LABEL

CATALOGUE: dict[str, str] = {
    "name": "OpenRSI Instrument Hall inventory",
    "url": "https://di-omics.github.io/autonomous-lab-instruments/",
    "repository": "https://github.com/di-omics/autonomous-lab-instruments",
    "commit": "5e04f51593d033afdb77d59703afe18e8a7440dc",
    "generated": "12 Dec 2026",
    "license": "MIT",
}

#: The catalogue's own words for its access classes (`meta.level_order.backend`), most open last.
SOFTWARE_ACCESS_LABEL: dict[str, str] = {
    "none_found": "no software route found",
    "vendor_software_only": "vendor software only",
    "vendor_remote_api": "vendor remote API",
    "vendor_sdk": "vendor SDK",
    "open_driver": "open driver",
}
HARDWARE_EVIDENCE_LABEL: dict[str, str] = {
    "none_found": "none found",
    "vendor_claim_only": "vendor claim only",
    "command_accepted": "a command was accepted on hardware",
    "outcome_measured": "an outcome was measured on hardware",
}
#: Access classes in which the catalogue lists a route another program could call.
_ROUTE_LISTED = frozenset({"vendor_remote_api", "vendor_sdk", "open_driver"})

CATALOGUE_NOTE = (
    "Instrument facts are copied from a public catalogue and have not been checked by Kalos. Kalos has no "
    "driver for any instrument and sends nothing to one. Naming an instrument changes no prediction."
)
ROUTE_LISTED_NOTE = (
    "The catalogue lists a route another program could call. Kalos has not tested it and does not use it: "
    "a proposed run still has to be set up on the instrument by a person or by your own integration."
)
NO_ROUTE_NOTE = (
    "The catalogue found only the vendor's own software, with no route another program could call. "
    "A proposed run has to be entered on the instrument by hand."
)

_SOURCE = "https://di-omics.github.io/autonomous-lab-instruments/"


def _entry(cid: str, manufacturer: str, model: str, device_type: str, vessel: str,
           software_access: str, hardware_evidence: str, source_url: str) -> dict[str, Any]:
    return {"key": cid.replace("-", "_"), "catalogue_id": cid, "manufacturer": manufacturer, "model": model,
            "device_type": device_type, "vessel": vessel, "software_access": software_access,
            "hardware_evidence": hardware_evidence, "source_url": source_url}


#: Every instrument the catalogue's inventory types as a bioreactor (six of 775), microbioreactors first.
INSTRUMENTS: tuple[dict[str, Any], ...] = (
    _entry("beckman-coulter-biolector-xt", "Beckman Coulter (m2p-labs)", "BioLector XT", "microbioreactor",
           "microbioreactor", "vendor_remote_api", "outcome_measured",
           "https://github.com/Constellab/gws_plate_reader/blob/8ebea7954fb13d8c99855eec5e84edc80a7f9385/"
           "src/gws_plate_reader/biolector_xt/grpc/biolectorxtremotecontrol.proto#L13"),
    _entry("sartorius-ambr-15-cell-culture", "Sartorius", "ambr 15 cell culture",
           "automated micro bioreactor system", "microbioreactor", "vendor_software_only", "vendor_claim_only",
           "https://www.sartorius.com/en/products/fermentation-bioreactors/ambr-multi-parallel-bioreactors/"
           "ambr-15-cell-culture"),
    _entry("getinge-micro-matrix", "Getinge (Applikon)", "micro-Matrix", "micro bioreactor",
           "microbioreactor", "vendor_software_only", "none_found",
           "https://www.labonline.com.au/content/life-science-clinical-diagnostics-instruments/product/"
           "applikon-biotechnology-micro-matrix-microbioreactor-948200895"),
    _entry("pioreactor-pioreactor-20ml", "Pioreactor", "Pioreactor 20ml", "open-source mini bioreactor",
           "microbioreactor", "open_driver", "vendor_claim_only",
           "https://github.com/PyLabRobot/pylabrobot/blob/757081535b9897dc0de94cd946c90e6ee9ab6d18/"
           "pylabrobot/pioreactor/bioreactors.py#L35"),
    _entry("sartorius-ambr-250-high-throughput", "Sartorius", "ambr 250 high throughput",
           "automated mini bioreactor system", "bench_bioreactor", "vendor_remote_api", "outcome_measured",
           "https://europepmc.org/article/PMC/PMC12779186"),
    _entry("eppendorf-dasbox-mini-bioreactor-system", "Eppendorf", "DASbox Mini Bioreactor System",
           "parallel mini bioreactor", "bench_bioreactor", "vendor_remote_api", "command_accepted",
           "https://www.eppendorf.com/us-en/Products/Bioprocess/Bioprocess-Controllers/"
           "DASbox-Mini-Bioreactor-System-p-76DX04MB"),
)
INSTRUMENT_KEYS: tuple[str, ...] = tuple(i["key"] for i in INSTRUMENTS)
_BY_KEY: dict[str, dict[str, Any]] = {i["key"]: i for i in INSTRUMENTS}
#: Maker then model; the maker is not repeated when the model name already starts with it.
INSTRUMENT_LABEL: dict[str, str] = {
    i["key"]: i["model"] if i["model"].startswith(i["manufacturer"]) else f"{i['manufacturer']} {i['model']}"
    for i in INSTRUMENTS
}


def instrument_record(key: str) -> dict[str, Any]:
    """The catalogue entry for `key` with its labels and the hand-off note. Raises `KeyError`."""
    i = _BY_KEY[key]
    listed = i["software_access"] in _ROUTE_LISTED
    return {**i, "label": INSTRUMENT_LABEL[key], "vessel_label": VESSEL_LABEL[i["vessel"]],
            "software_access_label": SOFTWARE_ACCESS_LABEL[i["software_access"]],
            "hardware_evidence_label": HARDWARE_EVIDENCE_LABEL[i["hardware_evidence"]],
            "route_listed": listed, "handoff_note": ROUTE_LISTED_NOTE if listed else NO_ROUTE_NOTE}


def vessel_mismatch(key: str, vessel: str | None) -> str:
    """"" when the stated vessel agrees with where Kalos files the instrument, else one sentence."""
    i = _BY_KEY[key]
    filed = VESSEL_LABEL[i["vessel"]]
    if vessel is None:
        return (f"No vessel is stated for this run. Kalos files the {INSTRUMENT_LABEL[key]} under {filed}, but "
                "does not fill the vessel in for you.")
    if vessel != i["vessel"]:
        return (f"The vessel is stated as {VESSEL_LABEL[vessel]}; Kalos files the {INSTRUMENT_LABEL[key]} under "
                f"{filed}. The stated vessel is the one used.")
    return ""
