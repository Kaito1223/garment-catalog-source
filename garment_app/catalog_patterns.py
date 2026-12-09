"""Curated historical garment and textile labels, independent of model classes."""

from dataclasses import dataclass
from typing import Final, NewType

PatternId = NewType("PatternId", str)


@dataclass(frozen=True, slots=True)
class CatalogPattern:
    """A stable label ID with one primary country association, not a usage list."""

    id: PatternId
    label: str
    aliases: tuple[str, ...] = ()
    country: str | None = None


# Naming references: https://camouflageindex.camopedia.org/index-2.html
# and https://camopedia.org/index.php/Main_Page (country pages and glossary).
CATALOG_PATTERNS: Final[tuple[CatalogPattern, ...]] = (
    CatalogPattern(PatternId("berezka"), "Berezka", aliases=("Берёзка",), country="Soviet Union"),
    CatalogPattern(PatternId("ttsko"), "TTSKO", aliases=("Butan", "Бутан"), country="Soviet Union"),
    CatalogPattern(PatternId("vsr93"), "VSR-93", aliases=("VSR93", "VSR 93"), country="Russia"),
    CatalogPattern(PatternId("vsr98"), "VSR-98", aliases=("VSR98", "VSR 98", "Flora"), country="Russia"),
    CatalogPattern(PatternId("emr"), "EMR", aliases=("Unified Camouflage Coloration",), country="Russia"),
    CatalogPattern(PatternId("plain_clothing"), "Plain clothing"),
    CatalogPattern(
        PatternId("us_woodland"),
        "US Woodland",
        aliases=("U.S. Woodland", "M81 Woodland"),
        country="United States",
    ),
    CatalogPattern(
        PatternId("ucp"), "UCP", aliases=("Universal Camouflage Pattern",), country="United States"
    ),
    CatalogPattern(
        PatternId("ocp"),
        "OCP",
        aliases=("Operational Camouflage Pattern", "Scorpion W2"),
        country="United States",
    ),
    CatalogPattern(
        PatternId("british_dpm"),
        "British DPM",
        aliases=("British Woodland DPM",),
        country="United Kingdom",
    ),
    CatalogPattern(PatternId("mtp"), "MTP", aliases=("Multi-Terrain Pattern",), country="United Kingdom"),
    CatalogPattern(
        PatternId("german_flecktarn"),
        "German Flecktarn",
        aliases=("5-Farb-Tarndruck",),
        country="Germany",
    ),
    CatalogPattern(
        PatternId("french_cce"), "French CCE", aliases=("Camouflage Centre Europe",), country="France"
    ),
    CatalogPattern(
        PatternId("m1942_frog_skin"),
        "US M1942 Frog Skin",
        aliases=("M1942 Spot Pattern", "Frogskin"),
        country="United States",
    ),
    CatalogPattern(PatternId("erdl"), "US ERDL", country="United States"),
    CatalogPattern(
        PatternId("us_six_color_desert"),
        "US Six-Color Desert",
        aliases=("Chocolate Chip",),
        country="United States",
    ),
    CatalogPattern(
        PatternId("us_three_color_desert"),
        "US Three-Color Desert",
        aliases=("Coffee Stain",),
        country="United States",
    ),
    CatalogPattern(PatternId("marpat_woodland"), "MARPAT Woodland", country="United States"),
    CatalogPattern(PatternId("marpat_desert"), "MARPAT Desert", country="United States"),
    # OCP and MultiCam are distinct: https://dair.nps.edu/handle/123456789/2726
    CatalogPattern(PatternId("multicam"), "MultiCam", country="United States"),
    # https://www.canada.ca/en/army/news-publications/2020/02/cadpat-uniquely-canadian-development.html
    CatalogPattern(
        PatternId("cadpat_tw"), "CADPAT TW", aliases=("CADPAT Temperate Woodland",), country="Canada"
    ),
    CatalogPattern(PatternId("cadpat_ar"), "CADPAT AR", aliases=("CADPAT Arid Regions",), country="Canada"),
    CatalogPattern(
        PatternId("cadpat_wo"), "CADPAT WO", aliases=("CADPAT Winter Operations",), country="Canada"
    ),
    CatalogPattern(PatternId("denison_brushstroke"), "British Denison Brushstroke", country="United Kingdom"),
    CatalogPattern(PatternId("british_desert_dpm"), "British Desert DPM", country="United Kingdom"),
    CatalogPattern(
        PatternId("splittermuster_31"),
        "German Splittermuster 31",
        aliases=("Buntfarbenmuster 31",),
        country="Germany",
    ),
    CatalogPattern(
        PatternId("german_wustentarn"),
        "German Wüstentarn",
        aliases=("3-Farb-Tarndruck",),
        country="Germany",
    ),
    CatalogPattern(PatternId("french_lizard"), "French Lizard", country="France"),
    CatalogPattern(PatternId("french_daguet"), "French Daguet", country="France"),
    CatalogPattern(
        PatternId("telo_mimetico_m1929"),
        "M1929 Telo Mimetico",
        aliases=("M29 Telo Mimetico",),
        country="Italy",
    ),
    CatalogPattern(PatternId("italian_vegetata"), "Italian Vegetata", country="Italy"),
    CatalogPattern(PatternId("belgian_jigsaw"), "Belgian Jigsaw", country="Belgium"),
    CatalogPattern(PatternId("danish_m84"), "Danish M/84", aliases=("Danish M84",), country="Denmark"),
    CatalogPattern(PatternId("swedish_m90"), "Swedish M90 Splinter", country="Sweden"),
    CatalogPattern(PatternId("swedish_m90k"), "Swedish M90K Desert", country="Sweden"),
    CatalogPattern(
        PatternId("norwegian_m98"), "Norwegian M98", aliases=("Norwegian M/98",), country="Norway"
    ),
    CatalogPattern(PatternId("finnish_m05_woodland"), "Finnish M05 Woodland", country="Finland"),
    CatalogPattern(PatternId("finnish_m05_snow"), "Finnish M05 Snow", country="Finland"),
    CatalogPattern(PatternId("wz93_pantera"), "Polish wz. 93 Pantera", country="Poland"),
    CatalogPattern(PatternId("czech_vz95"), "Czech vz. 95 Leaf", country="Czechia"),
    CatalogPattern(PatternId("swiss_taz90"), "Swiss TAZ 90 Woodland", country="Switzerland"),
    CatalogPattern(
        PatternId("portuguese_m1964_lizard"),
        "Portuguese M1964 Vertical Lizard",
        aliases=("M1963 Vertical Lizard",),
        country="Portugal",
    ),
    CatalogPattern(PatternId("australian_dpcu"), "Australian DPCU", aliases=("Auscam",), country="Australia"),
    CatalogPattern(PatternId("australian_dpdu"), "Australian DPDU", country="Australia"),
    CatalogPattern(
        PatternId("vietnamese_tiger_stripe"), "South Vietnamese Tiger Stripe", country="South Vietnam"
    ),
    CatalogPattern(PatternId("chinese_type07_woodland"), "Chinese Type 07 Woodland", country="China"),
    CatalogPattern(
        PatternId("singapore_saf_digital"), "Singapore SAF Temperate Digital", country="Singapore"
    ),
    CatalogPattern(PatternId("soldier_2000"), "South African Soldier 2000", country="South Africa"),
    CatalogPattern(PatternId("jordanian_ka2_desert"), "Jordanian KA2 Digital Desert", country="Jordan"),
)


_COUNTRY_ABBREVIATIONS: Final = {
    "usa": "United States",
    "u.s.a.": "United States",
    "u.s.": "United States",
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "ussr": "Soviet Union",
    "u.s.s.r.": "Soviet Union",
}

# Present-day membership, not membership when a textile was introduced.
# https://www.nato.int/en/about-us/organization/nato-member-countries
_NATO_COUNTRIES: Final = frozenset(
    {
        "Albania",
        "Belgium",
        "Bulgaria",
        "Canada",
        "Croatia",
        "Czechia",
        "Denmark",
        "Estonia",
        "Finland",
        "France",
        "Germany",
        "Greece",
        "Hungary",
        "Iceland",
        "Italy",
        "Latvia",
        "Lithuania",
        "Luxembourg",
        "Montenegro",
        "Netherlands",
        "North Macedonia",
        "Norway",
        "Poland",
        "Portugal",
        "Romania",
        "Slovakia",
        "Slovenia",
        "Spain",
        "Sweden",
        "Türkiye",
        "United Kingdom",
        "United States",
    }
)


def search_patterns(query: str) -> tuple[CatalogPattern, ...]:
    """Match a case-insensitive substring in labels, aliases, or country names.

    Whole-query country abbreviations and NATO filter by country metadata.
    Blank queries return the full catalog. Results follow catalog order.
    """
    needle = query.strip().casefold()
    if not needle:
        return CATALOG_PATTERNS

    if needle == "nato":
        return tuple(pattern for pattern in CATALOG_PATTERNS if pattern.country in _NATO_COUNTRIES)

    country = _COUNTRY_ABBREVIATIONS.get(needle)
    if country is not None:
        return tuple(pattern for pattern in CATALOG_PATTERNS if pattern.country == country)

    return tuple(
        pattern
        for pattern in CATALOG_PATTERNS
        if any(
            needle in field.casefold() for field in (pattern.label, *pattern.aliases, pattern.country or "")
        )
    )
