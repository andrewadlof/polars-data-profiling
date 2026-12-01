"""Configuration for the package."""

import warnings
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel as _PydanticModel
from pydantic import ConfigDict, Field, PrivateAttr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class BaseModel(_PydanticModel):
    """Base of the settings models.

    Numbers are accepted for string settings (``copyright_year: 2024`` in a
    YAML file) and unknown nested keys are ignored, as with pydantic 1, so
    configurations written for ydata-profiling (with settings this fork
    removed, such as ``plot.dpi``) still load. Unknown top-level settings
    are errors.
    """

    model_config = ConfigDict(coerce_numbers_to_str=True, extra="ignore")


def _merge_dictionaries(dict1: dict, dict2: dict) -> dict:
    """
    Recursive merge dictionaries.

    :param dict1: Base dictionary to merge.
    :param dict2: Dictionary to merge on top of base dictionary.
    :return: Merged dictionary
    """
    for key, val in dict1.items():
        if isinstance(val, dict):
            dict2_node = dict2.setdefault(key, {})
            _merge_dictionaries(val, dict2_node)
        else:
            if key not in dict2:
                dict2[key] = val

    return dict2


class Dataset(BaseModel):
    """Metadata of the dataset"""

    description: str = ""
    creator: str = ""
    author: str = ""
    copyright_holder: str = ""
    copyright_year: str = ""
    url: str = ""


class NumVars(BaseModel):
    quantiles: list[float] = [0.05, 0.25, 0.5, 0.75, 0.95]
    skewness_threshold: int = 20
    low_categorical_threshold: int = 5
    # Set to zero to disable
    chi_squared_threshold: float = 0.999


class TextVars(BaseModel):
    length: bool = True
    words: bool = True
    characters: bool = True
    redact: bool = False


class CatVars(BaseModel):
    length: bool = True
    characters: bool = True
    words: bool = True
    # if var has more than threshold categories, it's a text var
    cardinality_threshold: int = 50
    # if var has more than threshold % distinct values, it's a text var
    percentage_cat_threshold: float = 0.5
    imbalance_threshold: float = 0.5
    n_obs: int = 5
    # Set to zero to disable
    chi_squared_threshold: float = 0.999
    coerce_str_to_date: bool = False
    redact: bool = False
    histogram_largest: int = 50
    stop_words: list[str] = []
    dirty_categories: bool = False
    dirty_categories_threshold: float = 0.85


class BoolVars(BaseModel):
    n_obs: int = 3
    imbalance_threshold: float = 0.5

    # string to boolean mapping dict
    mappings: dict[str, bool] = {
        "t": True,
        "f": False,
        "yes": True,
        "no": False,
        "y": True,
        "n": False,
        "true": True,
        "false": False,
    }


class FileVars(BaseModel):
    active: bool = False


class PathVars(BaseModel):
    active: bool = False


class ImageVars(BaseModel):
    active: bool = False
    exif: bool = True
    hash: bool = True


class UrlVars(BaseModel):
    active: bool = False


class TimeseriesVars(BaseModel):
    active: bool = False
    sortby: str | None = None
    autocorrelation: float = 0.7
    lags: list[int] = [1, 7, 12, 24, 30]
    significance: float = 0.05
    pacf_acf_lag: int = 100
    autolag: str | None = "AIC"
    maxlag: int | None = None


class Univariate(BaseModel):
    num: NumVars = NumVars()
    text: TextVars = TextVars()
    cat: CatVars = CatVars()
    image: ImageVars = ImageVars()
    bool: BoolVars = BoolVars()
    path: PathVars = PathVars()
    file: FileVars = FileVars()
    url: UrlVars = UrlVars()
    timeseries: TimeseriesVars = TimeseriesVars()
    # "exact": count the values of every column (value counts, which hold every
    # distinct value in memory). "approximate": near-unique columns, whose
    # estimated distinct count exceeds value_counts_max_distinct_ratio of their
    # values (and inference's exact count bound), skip their value counts: no
    # frequency table, top value or extreme values. Their distinct count is
    # exact up to 65,536 distinct values, and an estimate (about 0.5% off,
    # shown with "≈") above that.
    distinct_count: Literal["exact", "approximate"] = "exact"
    value_counts_max_distinct_ratio: float = Field(default=0.5, ge=0, le=1)


class MissingPlot(BaseModel):
    # Force labels when there are > 50 variables
    force_labels: bool = True
    cmap: str = "RdBu"


class ImageType(Enum):
    """Format of the charts. Charts are always inline SVG."""

    svg = "svg"


class CorrelationPlot(BaseModel):
    cmap: str = "RdBu"
    bad: str = "#000000"


class Histogram(BaseModel):
    # Number of bins (set to 0 to automatically detect the bin size)
    bins: int = 50
    # Maximum number of bins (when bins=0)
    max_bins: int = 250
    x_axis_labels: bool = True
    density: bool = False


class CatFrequencyPlot(BaseModel):
    show: bool = True  # if false, the category frequency plot is turned off
    type: str = "bar"  # options: 'bar', 'pie'

    # The cat frequency plot is only rendered if the number of distinct values is
    # smaller or equal to "max_unique"
    max_unique: int = 10

    # Colors: a list of CSS colours (hex such as "#1f77b4" or names); the
    # report palette is used when unset
    colors: list[str] | None = None


class Plot(BaseModel):
    missing: MissingPlot = MissingPlot()
    # Charts are inline SVG; kept as a setting for compatibility
    image_format: ImageType = ImageType.svg
    correlation: CorrelationPlot = CorrelationPlot()
    histogram: Histogram = Histogram()
    scatter_threshold: int = 1000
    cat_freq: CatFrequencyPlot = CatFrequencyPlot()
    # Font used to lay out word clouds (optional `wordcloud` extra)
    font_path: Path | str | None = None


class Theme(Enum):
    light = "light"
    dark = "dark"
    # Follows the viewer's operating-system preference (prefers-color-scheme)
    auto = "auto"
    # Deprecated Bootswatch themes: rendered as ``light`` with the theme's
    # brand colour as accent (see ``LEGACY_THEME_ACCENTS``).
    united = "united"
    flatly = "flatly"
    cosmo = "cosmo"
    simplex = "simplex"


LEGACY_THEME_ACCENTS = {
    "united": "#e95420",
    "flatly": "#2c3e50",
    "cosmo": "#2780e3",
    "simplex": "#d9230f",
}
DEFAULT_PRIMARY_COLORS = ["#0d6efd", "#dc3545", "#198754"]


class Style(BaseModel):
    # Primary color used for plotting and text where applicable.
    @property
    def primary_color(self) -> str:
        # This attribute may be deprecated in the future, please use primary_colors[0]
        return self.primary_colors[0]

    # Primary color used for comparisons (default: blue, red, green).
    # The first colour is also the accent of the HTML report (links, buttons).
    primary_colors: list[str] = list(DEFAULT_PRIMARY_COLORS)

    # Base64-encoded logo image
    logo: str = ""

    # HTML theme: light (default when None), dark or auto. The Bootswatch
    # themes (united, flatly, cosmo, simplex) are deprecated.
    theme: Theme | None = None

    # Let the host page show through the report background (useful when the
    # report is embedded in notebooks, apps or iframes).
    transparent_background: bool = False

    @field_validator("theme", mode="before")
    @classmethod
    def _warn_legacy_theme(cls, value: Any) -> Any:
        name = value.value if isinstance(value, Theme) else value
        if isinstance(name, str) and name in LEGACY_THEME_ACCENTS:
            warnings.warn(
                f"The '{name}' HTML theme is deprecated and will be removed in a "
                "future release. The report now uses the light theme with "
                f"'{LEGACY_THEME_ACCENTS[name]}' as accent; use theme 'light', "
                "'dark' or 'auto' and html.style.primary_colors instead.",
                FutureWarning,
                stacklevel=2,
            )
        return value

    @property
    def theme_mode(self) -> str:
        """Colour mode of the HTML report: ``light``, ``dark`` or ``auto``."""
        if self.theme in (Theme.dark, Theme.auto):
            return self.theme.value
        return "light"

    @property
    def accent_color(self) -> str:
        """Accent colour of the HTML report.

        The first primary colour, unless a deprecated theme was selected while
        the primary colours were left at their defaults.
        """
        if (
            self.theme is not None
            and self.theme.value in LEGACY_THEME_ACCENTS
            and list(self.primary_colors) == DEFAULT_PRIMARY_COLORS
        ):
            return LEGACY_THEME_ACCENTS[self.theme.value]
        return self.primary_colors[0]

    # Labels used for comparing reports (private attribute)
    _labels: list[str] = PrivateAttr(["_"])


class Html(BaseModel):
    # Styling options for the HTML report
    style: Style = Style()

    # Show navbar
    navbar_show: bool = True

    # Minify the html
    minify_html: bool = True

    # Offline support
    use_local_assets: bool = True

    # If True, single file, else directory with assets
    inline: bool = True

    # Assets prefix if inline = True
    assets_prefix: str | None = None

    # Internal usage
    assets_path: str | None = None

    # Fluid page width (True) or a fixed 1400px column (False)
    full_width: bool = True


class Duplicates(BaseModel):
    # Most frequent duplicated rows shown (0: no table of rows)
    head: int = 10
    key: str = "# duplicates"
    # Count the duplicated rows (n_duplicates, p_duplicates and their alert),
    # also when no rows are shown
    count: bool = True


class Correlation(BaseModel):
    key: str = ""
    calculate: bool = Field(default=True)
    warn_high_correlations: int = Field(default=10)
    threshold: float = Field(default=0.5)
    n_bins: int = Field(default=10)


class Correlations(BaseModel):
    pearson: Correlation = Correlation(key="pearson")
    spearman: Correlation = Correlation(key="spearman")
    auto: Correlation = Correlation(key="auto")


class Interactions(BaseModel):
    # Set to False to disable scatter plots
    continuous: bool = True

    targets: list[str] = []


class Samples(BaseModel):
    head: int = 10
    tail: int = 10
    random: int = 0


class Variables(BaseModel):
    descriptions: dict = {}


class IframeAttribute(Enum):
    src = "src"
    srcdoc = "srcdoc"


class Iframe(BaseModel):
    height: str = "800px"
    width: str = "100%"
    attribute: IframeAttribute = IframeAttribute.srcdoc


class Notebook(BaseModel):
    """When in a Jupyter notebook"""

    iframe: Iframe = Iframe()


class Engine(BaseModel):
    """How the lazy queries of a profile are executed."""

    # Each batch of queries reads the source once, through a cache node shared by
    # the queries (a profile then reads its source about a dozen times, whatever
    # its number of columns). Off: every query scans only the columns it needs,
    # which lowers peak memory on very large Parquet files at the cost of more
    # reads.
    share_scans: bool = True
    # How queries trade memory for speed; never what the report contains.
    # "fast": Polars' default engine for small frames, streaming otherwise, 16
    # columns per pass. "low_memory": streaming, 4 columns per pass, and aggregations
    # that change a column's length (the date sample) in their own select.
    # "auto": "fast" when about three times the data fits in half of the
    # available memory, "low_memory" otherwise (see utils.memory).
    memory_mode: Literal["auto", "fast", "low_memory"] = "auto"
    # Polars engine used to collect: "in-memory", "streaming" or "gpu". "auto":
    # streaming, except for small frames in "fast" mode, where Polars chooses
    collect_engine: str = "auto"
    # Most columns whose aggregations are evaluated in one pass (type inference,
    # variable summaries and the missing-values matrix). None: all of them.
    # "auto": chosen by memory_mode (16, or 4 in low_memory). On very wide
    # tables a bound lowers peak memory; a projected source (Parquet) makes the
    # extra passes cheap.
    max_columns_per_pass: int | Literal["auto"] | None = "auto"

    @property
    def columns_per_pass(self) -> int | None:
        """``max_columns_per_pass``, with "auto" resolved by ``memory_mode``."""
        if self.max_columns_per_pass != "auto":
            return self.max_columns_per_pass
        return 4 if self.memory_mode == "low_memory" else 16

    @property
    def low_memory(self) -> bool:
        """Whether queries are arranged for the lowest peak memory."""
        return self.memory_mode == "low_memory"


class Report(BaseModel):
    # Numeric precision for displaying statistics
    precision: int = 8


class Settings(BaseSettings):
    # Settings can also come from PROFILE_* environment variables
    model_config = SettingsConfigDict(
        env_prefix="profile_", extra="forbid", coerce_numbers_to_str=True
    )

    # Title of the document
    title: str = "Profiling Report"

    dataset: Dataset = Dataset()
    variables: Variables = Variables()
    infer_dtypes: bool = True

    # Show the description at each variable (in addition to the overview tab)
    show_variable_description: bool = True

    # Number of workers (0=multiprocessing.cpu_count())
    pool_size: int = 0

    # Show the progress bar
    progress_bar: bool = True

    # Per variable type description settings
    vars: Univariate = Univariate()

    # Sort the variables. Possible values: ascending, descending or None (leaves original sorting)
    sort: str | None = None

    missing_diagrams: dict[str, bool] = {
        "bar": True,
        "matrix": True,
        "heatmap": True,
    }

    correlation_table: bool = True

    correlations: dict[str, Correlation] = {
        "auto": Correlation(key="auto", calculate=True),
        "spearman": Correlation(key="spearman", calculate=False),
        "pearson": Correlation(key="pearson", calculate=False),
        "cramers": Correlation(key="cramers", calculate=False),
        "kendall": Correlation(key="kendall", calculate=False),
    }

    interactions: Interactions = Interactions()

    categorical_maximum_correlation_distinct: int = 100
    # Use `deep` flag for memory_usage
    memory_deep: bool = False
    plot: Plot = Plot()
    duplicates: Duplicates = Duplicates()
    samples: Samples = Samples()

    reject_variables: bool = True

    # The number of observations to show
    n_obs_unique: int = 10
    n_freq_table_max: int = 10
    n_extreme_obs: int = 10

    # Query execution
    engine: Engine = Engine()

    # Report rendering
    report: Report = Report()
    html: Html = Html()
    notebook: Notebook = Notebook()

    def update(self, updates: dict) -> "Settings":
        """A copy of these settings with ``updates`` merged in (nested dicts
        are merged key by key)."""
        update = _merge_dictionaries(self.model_dump(), updates)
        return type(self).model_validate(update)

    @staticmethod
    def from_file(config_file: Path | str) -> "Settings":
        """Create a Settings object from a yaml file.

        Args:
            config_file: yaml file path
        Returns:
            Settings
        """
        with open(config_file) as f:
            data = yaml.safe_load(f)

        return Settings.model_validate(data)


class Config:
    arg_groups: dict[str, Any] = {
        "sensitive": {
            "samples": None,
            # The duplicated rows show values; their count does not
            "duplicates": {"head": 0, "count": True},
            "vars": {"cat": {"redact": True}, "text": {"redact": True}},
        },
        # Kept for backwards compatibility: the Bootswatch themes are gone,
        # these presets now only set the accent colour.
        "flatly_theme": {
            "html": {
                "style": {
                    "theme": Theme.light,
                    "primary_colors": ["#2c3e50", "#e74c3c", "#18bc9c"],
                }
            }
        },
        "united_theme": {
            "html": {
                "style": {
                    "theme": Theme.light,
                    "primary_colors": ["#d34615", "#772953", "#38b44a"],
                }
            }
        },
        "explorative": {
            "vars": {
                "cat": {"characters": True, "words": True},
                "url": {"active": True},
                "path": {"active": True},
                "file": {"active": True},
                "image": {"active": True},
            },
            "n_obs_unique": 10,
            "n_extreme_obs": 10,
            "n_freq_table_max": 10,
            "memory_deep": True,
        },
    }

    _shorthands = {
        "dataset": {
            "creator": "",
            "author": "",
            "description": "",
            "copyright_holder": "",
            "copyright_year": "",
            "url": "",
        },
        "samples": {"head": 0, "tail": 0, "random": 0},
        "duplicates": {"head": 0, "count": False},
        "interactions": {"targets": [], "continuous": False},
        "missing_diagrams": {
            "bar": False,
            "matrix": False,
            "heatmap": False,
        },
        "correlations": {
            "auto": {"calculate": False},
            "pearson": {"calculate": False},
            "spearman": {"calculate": False},
            "kendall": {"calculate": False},
            "cramers": {"calculate": False},
        },
        "correlation_table": True,
    }

    @staticmethod
    def get_arg_groups(key: str) -> dict:
        kwargs = Config.arg_groups[key]
        shorthand_args, _ = Config.shorthands(kwargs, split=False)
        return shorthand_args

    @staticmethod
    def shorthands(kwargs: dict, split: bool = True) -> tuple[dict, dict]:
        shorthand_args = {}
        if not split:
            shorthand_args = kwargs
        for key, value in list(kwargs.items()):
            if value is None and key in Config._shorthands:
                shorthand_args[key] = Config._shorthands[key]
                if split:
                    del kwargs[key]

        if split:
            return shorthand_args, kwargs
        else:
            return shorthand_args, {}


# Settings that only change how a report looks, which a report rebuilt from its
# JSON (``ProfileReport.from_json``) accepts...
PRESENTATION_SETTINGS = {"title", "html", "plot", "report", "notebook", "progress_bar"}
# ...except these, which change what is computed
DATA_SETTINGS = {
    "plot.histogram.bins",
    "plot.histogram.max_bins",
    "plot.histogram.density",
    "plot.cat_freq.max_unique",
    "plot.scatter_threshold",
}


def _setting_paths(prefix: str, value: Any) -> list[str]:
    if isinstance(value, dict):
        return [
            path
            for key, item in value.items()
            for path in _setting_paths(f"{prefix}.{key}", item)
        ]
    return [prefix]


def presentation_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Check that ``settings`` only change how a report looks.

    Args:
        settings: top-level settings; nested ones as dicts or settings models.

    Returns:
        The settings as nested dicts, to merge with ``Settings.update``.

    Raises:
        ValueError: a setting changes what is computed, so needs the data.
    """
    out: dict[str, Any] = {}
    rejected: list[str] = []
    for key, value in settings.items():
        if isinstance(value, _PydanticModel):
            value = value.model_dump(exclude_unset=True)
        if key not in PRESENTATION_SETTINGS:
            rejected.append(key)
            continue
        rejected += [
            path
            for path in _setting_paths(key, value)
            if any(path == d or path.startswith(d + ".") for d in DATA_SETTINGS)
            or any(d.startswith(path + ".") for d in DATA_SETTINGS)
        ]
        out[key] = value
    if rejected:
        raise ValueError(
            "A report rebuilt from its JSON has no data, so it only takes settings "
            "that change how it looks (title, html, plot, report, notebook, "
            f"progress_bar). These need the data: {', '.join(sorted(rejected))}. "
            "Profile the data again to change them."
        )
    return out
