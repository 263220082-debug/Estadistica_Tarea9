"""Genera un dataset sintetico y un informe de analisis conjoint de eleccion.

Uso:
    python analisis_conjoint_energia.py

Las salidas (CSV, graficas e informe DOCX) se crean junto a este archivo.
No se descargan ni consultan datos externos.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr


BASE_DIR = Path(__file__).resolve().parent
FIGURE_DIR = BASE_DIR / "figuras_conjoint"
DATA_PATH = BASE_DIR / "dataset_sintetico_conjoint_energia.csv"
REPORT_PATH = BASE_DIR / "Actividad_9_Estadistica_Aplicada_Informe.docx"
SEED = 20261205
N_RESPONDENTS = 240
N_TASKS = 8
N_OFFERS = 3

FEATURES = [
    "price_per_100",
    "solar",
    "app_basic",
    "app_advanced",
    "installation_included",
    "no_purchase",
]
FEATURE_LABELS = {
    "price_per_100": "Precio (por cada $100 MXN)",
    "solar": "Energia solar",
    "app_basic": "App con monitoreo basico",
    "app_advanced": "App con analitica avanzada",
    "installation_included": "Instalacion incluida",
    "no_purchase": "No contratar",
}
TRUE_BETA = np.array([-0.62, 0.72, 0.25, 0.62, 0.43, -0.25])

PRICE_LEVELS = [149, 249, 349]
SOURCE_LEVELS = ["Red verde", "Solar"]
APP_LEVELS = ["Sin app", "Monitoreo basico", "Analitica avanzada"]
INSTALL_LEVELS = ["Autoinstalacion", "Incluida"]


def create_profiles(rng: np.random.Generator) -> list[dict[str, object]]:
    profiles = [
        {
            "price_mxn": price,
            "energy_source": source,
            "app_insights": app,
            "installation": installation,
        }
        for price, source, app, installation in product(
            PRICE_LEVELS, SOURCE_LEVELS, APP_LEVELS, INSTALL_LEVELS
        )
    ]
    rng.shuffle(profiles)
    return profiles


def design_row(profile: dict[str, object], no_purchase: bool = False) -> list[float]:
    if no_purchase:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    return [
        float(profile["price_mxn"]) / 100.0,
        float(profile["energy_source"] == "Solar"),
        float(profile["app_insights"] == "Monitoreo basico"),
        float(profile["app_insights"] == "Analitica avanzada"),
        float(profile["installation"] == "Incluida"),
        0.0,
    ]


def generate_dataset() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(SEED)
    profiles = create_profiles(rng)
    records: list[dict[str, object]] = []
    set_number = 0

    for respondent_number in range(1, N_RESPONDENTS + 1):
        respondent_id = f"R{respondent_number:03d}"
        for task_number in range(1, N_TASKS + 1):
            set_number += 1
            selected = rng.choice(len(profiles), size=N_OFFERS, replace=False)
            alternatives = [profiles[int(index)] for index in selected]
            rows = [design_row(profile) for profile in alternatives]
            rows.append(design_row({}, no_purchase=True))
            design = np.asarray(rows, dtype=float)
            utilities = design @ TRUE_BETA
            errors = -np.log(-np.log(rng.uniform(size=len(utilities))))
            chosen_index = int(np.argmax(utilities + errors))
            choice_set_id = f"{respondent_id}_T{task_number:02d}"

            for alternative_index, profile in enumerate(alternatives):
                records.append(
                    {
                        "respondent_id": respondent_id,
                        "choice_set_id": choice_set_id,
                        "task_number": task_number,
                        "alternative": chr(ord("A") + alternative_index),
                        "price_mxn": int(profile["price_mxn"]),
                        "energy_source": profile["energy_source"],
                        "app_insights": profile["app_insights"],
                        "installation": profile["installation"],
                        "chosen": int(alternative_index == chosen_index),
                    }
                )
            records.append(
                {
                    "respondent_id": respondent_id,
                    "choice_set_id": choice_set_id,
                    "task_number": task_number,
                    "alternative": "No contratar",
                    "price_mxn": 0,
                    "energy_source": "No aplica",
                    "app_insights": "No aplica",
                    "installation": "No aplica",
                    "chosen": int(chosen_index == N_OFFERS),
                }
            )

    data = pd.DataFrame.from_records(records)
    data.to_csv(DATA_PATH, index=False, encoding="utf-8-sig")
    return data


def build_design_matrix(data: pd.DataFrame) -> np.ndarray:
    return np.asarray(
        [
            design_row(
                {
                    "price_mxn": row.price_mxn,
                    "energy_source": row.energy_source,
                    "app_insights": row.app_insights,
                    "installation": row.installation,
                },
                no_purchase=row.alternative == "No contratar",
            )
            for row in data.itertuples(index=False)
        ],
        dtype=float,
    )


def fit_conditional_logit(
    data: pd.DataFrame, design: np.ndarray
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    groups = [
        np.asarray(index)
        for _, index in data.groupby("choice_set_id", sort=False).indices.items()
    ]
    chosen = data["chosen"].to_numpy(dtype=float)

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        negative_log_likelihood = 0.0
        gradient = np.zeros_like(beta)
        for indices in groups:
            x_group = design[indices]
            values = x_group @ beta
            probabilities = np.exp(values - logsumexp(values))
            selected = int(np.argmax(chosen[indices]))
            negative_log_likelihood += logsumexp(values) - values[selected]
            gradient += probabilities @ x_group - x_group[selected]
        return float(negative_log_likelihood), gradient

    result = minimize(
        objective,
        x0=np.zeros(design.shape[1]),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 1000},
    )
    if not result.success and np.linalg.norm(result.jac) > 1e-5:
        raise RuntimeError(f"No convergio el modelo conjoint: {result.message}")
    beta = result.x

    information = np.zeros((design.shape[1], design.shape[1]))
    respondent_scores: dict[str, np.ndarray] = {}
    respondent_ids = data["respondent_id"].to_numpy()
    for indices in groups:
        x_group = design[indices]
        values = x_group @ beta
        probabilities = np.exp(values - logsumexp(values))
        mean_x = probabilities @ x_group
        centered = x_group - mean_x
        information += (centered.T * probabilities) @ centered
        selected = int(np.argmax(chosen[indices]))
        score = x_group[selected] - mean_x
        respondent = str(respondent_ids[indices[0]])
        respondent_scores.setdefault(respondent, np.zeros(design.shape[1]))
        respondent_scores[respondent] += score

    bread = np.linalg.pinv(information)
    meat = sum(np.outer(score, score) for score in respondent_scores.values())
    n_clusters = len(respondent_scores)
    correction = (n_clusters / (n_clusters - 1)) * (
        (len(groups) - 1) / (len(groups) - len(beta))
    )
    covariance = bread @ meat @ bread * correction
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    z_values = beta / standard_errors
    p_values = 2 * ndtr(-np.abs(z_values))
    output = pd.DataFrame(
        {
            "feature": FEATURES,
            "label": [FEATURE_LABELS[name] for name in FEATURES],
            "generating_coefficient": TRUE_BETA,
            "coefficient": beta,
            "std_error_clustered": standard_errors,
            "ci_low": beta - 1.96 * standard_errors,
            "ci_high": beta + 1.96 * standard_errors,
            "p_value": p_values,
        }
    )
    return beta, covariance, output


def willingness_to_pay(
    beta: np.ndarray, covariance: np.ndarray, estimates: pd.DataFrame
) -> pd.DataFrame:
    price_index = FEATURES.index("price_per_100")
    price_beta = beta[price_index]
    if price_beta >= 0:
        raise RuntimeError("El coeficiente estimado del precio no es negativo.")
    rows = []
    for feature in FEATURES:
        if feature in ("price_per_100", "no_purchase"):
            continue
        feature_index = FEATURES.index(feature)
        coefficient = beta[feature_index]
        value = -100 * coefficient / price_beta
        gradient = np.zeros(len(FEATURES))
        gradient[feature_index] = -100 / price_beta
        gradient[price_index] = 100 * coefficient / price_beta**2
        standard_error = float(np.sqrt(gradient @ covariance @ gradient))
        rows.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS[feature],
                "wtp_mxn": value,
                "ci_low": value - 1.96 * standard_error,
                "ci_high": value + 1.96 * standard_error,
                "coefficient": coefficient,
                "p_value": float(
                    estimates.loc[estimates["feature"] == feature, "p_value"].iloc[0]
                ),
            }
        )
    return pd.DataFrame(rows)


def create_figures(
    data: pd.DataFrame,
    estimates: pd.DataFrame,
    wtp: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> dict[str, Path]:
    FIGURE_DIR.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    paths = {}
    green, blue, coral = "#167D68", "#3478A8", "#D77A45"

    figure, axis = plt.subplots(figsize=(8.4, 4.5))
    plot_data = estimates.iloc[::-1].reset_index(drop=True)
    colors = [coral if value < 0 else green for value in plot_data["coefficient"]]
    axis.errorbar(
        plot_data["coefficient"],
        np.arange(len(plot_data)),
        xerr=[
            plot_data["coefficient"] - plot_data["ci_low"],
            plot_data["ci_high"] - plot_data["coefficient"],
        ],
        fmt="none",
        ecolor="#6D7B84",
        capsize=3,
        zorder=1,
    )
    axis.scatter(plot_data["coefficient"], np.arange(len(plot_data)), c=colors, s=48, zorder=2)
    axis.axvline(0, color="#53636C", linewidth=1, linestyle="--")
    axis.set_yticks(np.arange(len(plot_data)), plot_data["label"])
    axis.set_xlabel("Coeficiente de utilidad (IC 95% con errores agrupados por persona)")
    axis.set_title("Figura 1. Preferencias estimadas por atributo")
    axis.grid(axis="x", alpha=0.18)
    figure.tight_layout()
    paths["coefficients"] = FIGURE_DIR / "figura_1_coeficientes.png"
    figure.savefig(paths["coefficients"], dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.4, 3.8))
    plot_wtp = wtp.iloc[::-1].reset_index(drop=True)
    axis.errorbar(
        plot_wtp["wtp_mxn"],
        np.arange(len(plot_wtp)),
        xerr=[
            plot_wtp["wtp_mxn"] - plot_wtp["ci_low"],
            plot_wtp["ci_high"] - plot_wtp["wtp_mxn"],
        ],
        fmt="o",
        color=blue,
        ecolor="#75828A",
        capsize=4,
        markersize=6,
    )
    axis.axvline(0, color="#53636C", linewidth=1, linestyle="--")
    axis.set_yticks(np.arange(len(plot_wtp)), plot_wtp["label"])
    axis.set_xlabel("Disposicion a pagar adicional estimada (MXN al mes, IC 95%)")
    axis.set_title("Figura 2. Valor monetario de las mejoras del plan")
    axis.grid(axis="x", alpha=0.18)
    figure.tight_layout()
    paths["wtp"] = FIGURE_DIR / "figura_2_disposicion_pagar.png"
    figure.savefig(paths["wtp"], dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.8, 4.2))
    axis.plot(
        sensitivity["price_mxn"],
        sensitivity["choice_probability"] * 100,
        marker="o",
        linewidth=2.5,
        color=green,
    )
    for price, probability in zip(
        sensitivity["price_mxn"], sensitivity["choice_probability"]
    ):
        axis.annotate(
            f"{probability:.0%}",
            (price, probability * 100),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=green,
            fontweight="bold",
        )
    axis.set_xticks(
        sensitivity["price_mxn"],
        [f"${price}" for price in sensitivity["price_mxn"]],
    )
    axis.set_ylabel("Probabilidad de elegir el plan objetivo (%)")
    axis.set_xlabel("Precio mensual del plan objetivo (MXN)")
    axis.set_title("Figura 3. Sensibilidad de eleccion ante el precio")
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    paths["sensitivity"] = FIGURE_DIR / "figura_3_sensibilidad_precio.png"
    figure.savefig(paths["sensitivity"], dpi=180, bbox_inches="tight")
    plt.close(figure)
    return paths


def predict_price_sensitivity(beta: np.ndarray) -> pd.DataFrame:
    target_attributes = {
        "energy_source": "Solar",
        "app_insights": "Analitica avanzada",
        "installation": "Incluida",
    }
    competitors = [
        {
            "price_mxn": 249,
            "energy_source": "Red verde",
            "app_insights": "Sin app",
            "installation": "Autoinstalacion",
        },
        {
            "price_mxn": 349,
            "energy_source": "Solar",
            "app_insights": "Monitoreo basico",
            "installation": "Autoinstalacion",
        },
    ]
    rows = []
    for price in PRICE_LEVELS:
        alternatives = [
            {**target_attributes, "price_mxn": price},
            *competitors,
            {},
        ]
        matrix = np.asarray(
            [
                design_row(alternative, no_purchase=index == len(alternatives) - 1)
                for index, alternative in enumerate(alternatives)
            ]
        )
        probabilities = np.exp(matrix @ beta - logsumexp(matrix @ beta))
        rows.append(
            {"price_mxn": price, "choice_probability": float(probabilities[0])}
        )
    return pd.DataFrame(rows)


def set_cell_shading(cell, fill: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shading)


def format_table(table, header: bool = True) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Light Shading Accent 1"
    for row_index, row in enumerate(table.rows):
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(2)
                for run in paragraph.runs:
                    run.font.size = Pt(8.5)
            if header and row_index == 0:
                set_cell_shading(cell, "174A55")
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)


def add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = text
    for row in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = text
    format_table(table)


def add_caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(8)
    run = paragraph.add_run(text)
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(83, 99, 108)


def money(value: float) -> str:
    return f"${value:,.0f} MXN"


def create_report(
    data: pd.DataFrame,
    estimates: pd.DataFrame,
    wtp: pd.DataFrame,
    figures: dict[str, Path],
    beta: np.ndarray,
    sensitivity: pd.DataFrame,
) -> None:
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    section.header_distance = Inches(0.3)
    section.footer_distance = Inches(0.3)

    styles = document.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(10)
    styles["Normal"].paragraph_format.space_after = Pt(6)
    for style_name, size, color in [
        ("Title", 28, "174A55"),
        ("Heading 1", 17, "174A55"),
        ("Heading 2", 13, "167D68"),
        ("Heading 3", 11, "3478A8"),
    ]:
        style = styles[style_name]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)

    header = section.header.paragraphs[0]
    header.text = "ESTADISTICA APLICADA  |  ACTIVIDAD 9"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in header.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(100, 115, 122)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Analisis reproducible con datos sinteticos  |  Maestria en Inteligencia Artificial").font.size = Pt(8)

    cover = document.add_paragraph()
    cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cover.paragraph_format.space_before = Pt(88)
    run = cover.add_run("ACTIVIDAD 9")
    run.bold = True
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(22, 125, 104)
    title = document.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("Preferencias de consumidores\npor energia residencial sustentable")
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("Analisis conjoint de eleccion con datos sinteticos")
    run.font.size = Pt(15)
    run.font.color.rgb = RGBColor(83, 99, 108)
    document.add_paragraph("")
    for text in [
        "Estadistica Aplicada",
        "Maestria en Inteligencia Artificial",
        "Integrante(s): ______________________________",
        "Fecha: diciembre de 2026",
    ]:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.add_run(text).font.size = Pt(11)
    document.add_page_break()

    document.add_heading("Resumen ejecutivo", level=1)
    price_beta = float(beta[FEATURES.index("price_per_100")])
    solar = wtp.loc[wtp["feature"] == "solar"].iloc[0]
    advanced = wtp.loc[wtp["feature"] == "app_advanced"].iloc[0]
    install = wtp.loc[wtp["feature"] == "installation_included"].iloc[0]
    selected_none = float(data.loc[data["alternative"] == "No contratar", "chosen"].mean())
    document.add_paragraph(
        f"Se construyo un experimento de eleccion sintetico con {N_RESPONDENTS} perfiles de "
        f"respondente, {N_TASKS} tareas por persona y tres planes por tarea, mas la opcion "
        f"de no contratar. El conjunto contiene {len(data):,} filas y {data['choice_set_id'].nunique():,} "
        "situaciones de eleccion. Un modelo logit condicional indica que el precio reduce "
        f"la utilidad (coeficiente por $100 MXN: {price_beta:.2f}); frente a energia de red verde, "
        f"la opcion solar representa una disposicion a pagar estimada de {money(solar['wtp_mxn'])}; "
        f"la analitica avanzada, {money(advanced['wtp_mxn'])}; y la instalacion incluida, "
        f"{money(install['wtp_mxn'])}. La opcion de no contratar fue elegida en "
        f"{selected_none:.1%} de las tareas. Son resultados del mecanismo de simulacion, "
        "no estimaciones de consumidores reales."
    )
    document.add_paragraph(
        "El valor principal del ejercicio es metodologico: muestra como traducir elecciones "
        "entre atributos en utilidades relativas y valores monetarios, manteniendo trazabilidad "
        "completa entre el generador, el CSV, el analisis y las figuras."
    )

    document.add_heading("I. Contexto y descripcion de los datos", level=1)
    document.add_heading("I.1. Fuente y alcance", level=2)
    document.add_paragraph(
        "El enunciado menciona Kaggle como punto de partida para explorar datasets. Para este "
        "trabajo, siguiendo la instruccion de no descargar datos desde esa plataforma, no se "
        "consulto ni utilizo Kaggle. Se genero desde cero un dataset sintetico, reproducible "
        "y sin informacion personal real. Por tanto, las observaciones no representan una "
        "encuesta ni describen el mercado mexicano."
    )
    document.add_heading("I.2. Tema y unidad de analisis", level=2)
    document.add_paragraph(
        "El escenario es una empresa ficticia, Brisa Solar, que ofrece planes mensuales de "
        "energia residencial sustentable. Cada unidad observada es una alternativa mostrada "
        "a una persona en una tarea; las personas eligen una entre tres configuraciones y "
        "la opcion de no contratar. Se generaron aleatoriamente 240 respondentes x 8 tareas "
        "x 4 alternativas = 7,680 filas. Las alternativas de producto combinan niveles de "
        "precio, origen de energia, analitica en una app e instalacion."
    )
    document.add_heading("I.3. Variables", level=2)
    variable_rows = [
        ["respondent_id", "Identificador sintetico de la persona (R001-R240); no identifica a una persona real."],
        ["choice_set_id", "Identifica una tarea de eleccion y agrupa las cuatro alternativas presentadas."],
        ["task_number", "Orden de la tarea dentro del respondente (1 a 8)."],
        ["alternative", "Opcion mostrada: A, B, C o No contratar."],
        ["price_mxn", "Precio mensual del plan en pesos mexicanos: $149, $249 o $349; cero para no contratar."],
        ["energy_source", "Origen del suministro: Red verde o Solar; No aplica para no contratar."],
        ["app_insights", "Servicio digital: Sin app, Monitoreo basico o Analitica avanzada; No aplica si no se contrata."],
        ["installation", "Modalidad: Autoinstalacion o Incluida; No aplica si no se contrata."],
        ["chosen", "Indicador binario: 1 para la alternativa elegida en su tarea y 0 para las demas."],
    ]
    add_table(document, ["Variable", "Definicion"], variable_rows)

    document.add_heading("II. Analisis conjoint", level=1)
    document.add_heading("II.1. Metodo y especificacion", level=2)
    document.add_paragraph(
        "Se aplico un analisis conjoint basado en elecciones discretas, estimado como logit "
        "condicional. Es adecuado porque cada respondente elige una alternativa entre varias "
        "opciones que difieren en atributos observables; el metodo descompone esas elecciones "
        "en contribuciones parciales de precio, energia solar, nivel de app e instalacion. "
        "A diferencia de pedir una calificacion global, el diseño obliga a compensar mejoras "
        "del servicio con un precio mayor."
    )
    document.add_paragraph(
        "La utilidad sistematica de una alternativa j en la tarea t se especifico como "
        "U_jt = beta_precio*(precio/100) + beta_solar*solar + beta_basica*app_basica + "
        "beta_avanzada*app_avanzada + beta_instalacion*instalacion_incluida + "
        "beta_no_contratar*no_contratar + error. Las categorias de referencia del plan son "
        "Red verde, Sin app y Autoinstalacion. El precio se escala por $100 MXN; la opcion "
        "de no contratar tiene un indicador propio. La probabilidad condicional es el "
        "softmax de la utilidad dentro de cada tarea. Los errores estandar se agrupan por "
        "respondente para considerar que una persona contesta varias tareas."
    )
    document.add_paragraph(
        "La simulacion genera elecciones a partir de utilidades con parametros fijados "
        "previamente y errores aleatorios tipo Gumbel. Se ajusta el modelo por maxima "
        "verosimilitud condicional y se calculan intervalos de confianza del 95% con "
        "varianza robusta agrupada."
    )
    document.add_heading("II.2. Justificacion y utilidad", level=2)
    document.add_paragraph(
        "El conjoint permite comparar configuraciones que aun no existen en el mercado y "
        "estimar el intercambio entre precio y prestaciones. Para una empresa, los resultados "
        "pueden orientar el diseno de paquetes, priorizar atributos, fijar rangos de precio "
        "y descartar mejoras cuyo valor percibido no compense su costo. El analisis no "
        "demuestra causalidad en consumidores reales: los perfiles son sinteticos y la "
        "preferencia se construyo con una regla simulada."
    )
    document.add_heading("II.3. Resultados estimados", level=2)
    document.add_paragraph(
        "Un coeficiente positivo indica que el atributo aumenta la utilidad relativa frente "
        "a su nivel de referencia; un coeficiente negativo indica una disminucion. El "
        "coeficiente de precio esta expresado por cada $100 MXN mensuales. Los intervalos "
        "robustos y valores p se muestran para transparencia; dado el origen sintetico, "
        "no deben interpretarse como evidencia sobre una poblacion real."
    )
    coefficient_rows = []
    for row in estimates.itertuples(index=False):
        coefficient_rows.append(
            [
                row.label,
                f"{row.generating_coefficient:.2f}",
                f"{row.coefficient:.3f}",
                f"[{row.ci_low:.3f}, {row.ci_high:.3f}]",
                f"{row.p_value:.4f}",
            ]
        )
    add_table(
        document,
        ["Atributo", "Parametro generador", "Estimacion", "IC 95% robusto", "Valor p"],
        coefficient_rows,
    )
    add_caption(
        document,
        "Tabla 1. Parametros fijados para generar los datos y coeficientes estimados; "
        "errores agrupados por respondente.",
    )
    document.add_picture(str(figures["coefficients"]), width=Inches(6.6))
    add_caption(document, "Figura 1. Estimaciones puntuales e intervalos de confianza del 95%.")
    document.add_paragraph(
        f"En esta simulacion, el precio tiene coeficiente {price_beta:.3f}; un cambio de "
        "$100 MXN mensuales reduce la utilidad esperada del plan. La energia solar tiene "
        f"coeficiente {float(estimates.loc[estimates['feature'] == 'solar', 'coefficient'].iloc[0]):.3f}, "
        "por lo que se prefiere a la referencia de red verde manteniendo lo demas constante. "
        "La analitica avanzada y la instalacion incluida tambien aportan utilidad positiva "
        "en los datos generados. El monitoreo basico se interpreta comparado con no tener app, "
        "y no debe confundirse con el salto adicional entre los niveles basico y avanzado."
    )
    document.add_paragraph(
        "Como comprobacion interna, los coeficientes estimados recuperan el signo de los "
        "seis parametros usados por el generador y cada valor fijado cae dentro de su "
        "intervalo robusto del 95%. Esta recuperacion valida el flujo de simulacion y ajuste "
        "en este ejemplo, pero no sustituye una validacion con datos externos."
    )

    document.add_heading("II.4. Disposicion a pagar e interpretacion", level=2)
    document.add_paragraph(
        "La disposicion a pagar (DAP) por un atributo se calcula como -100*beta_atributo/"
        "beta_precio, en pesos mensuales. Es un intercambio marginal del modelo: indica el "
        "incremento de precio que compensa, en utilidad, el cambio desde la categoria de "
        "referencia, manteniendo constantes los otros atributos. No es una tarifa recomendada "
        "ni una prediccion directa de ventas."
    )
    wtp_rows = [
        [
            row.label,
            money(row.wtp_mxn),
            f"[{money(row.ci_low)}, {money(row.ci_high)}]",
            f"{row.p_value:.4f}",
        ]
        for row in wtp.itertuples(index=False)
    ]
    add_table(document, ["Mejora sobre referencia", "DAP estimada", "IC 95%", "Valor p"], wtp_rows)
    add_caption(document, "Tabla 2. DAP marginal mensual con intervalos delta-method.")
    document.add_picture(str(figures["wtp"]), width=Inches(6.6))
    add_caption(document, "Figura 2. DAP estimada por atributo con intervalos del 95%.")
    top_value = wtp.sort_values("wtp_mxn").iloc[-1]
    document.add_paragraph(
        f"La mejora con mayor DAP puntual en esta corrida es «{top_value['label']}» "
        f"({money(top_value['wtp_mxn'])} mensuales sobre su referencia). Las DAP pueden ser "
        "negativas si una mejora no resulta atractiva en la muestra sintetica; sus intervalos "
        "pueden ser amplios porque son cocientes entre coeficientes estimados. Para decidir "
        "una oferta, convendria contrastarlas con costos de implementacion y validarlas con "
        "un experimento real."
    )

    document.add_heading("Simulacion de sensibilidad al precio", level=2)
    document.add_paragraph(
        "Como ilustracion de uso, se calculo la probabilidad de eleccion de un plan objetivo "
        "(energia solar, analitica avanzada e instalacion incluida) cuando su precio cambia "
        "entre los tres niveles experimentales. Se mantienen fijas dos alternativas "
        "competidoras y la opcion de no contratar. Son probabilidades condicionales del "
        "modelo para ese escenario concreto, no cuotas de mercado."
    )
    sensitivity_rows = [
        [money(row.price_mxn), f"{row.choice_probability:.1%}"]
        for row in sensitivity.itertuples(index=False)
    ]
    add_table(document, ["Precio del plan objetivo", "Probabilidad de eleccion"], sensitivity_rows)
    add_caption(
        document,
        "Tabla 3. Escenario: plan solar con analitica avanzada e instalacion incluida, "
        "dos competidores fijos y opcion de no contratar.",
    )
    document.add_picture(str(figures["sensitivity"]), width=Inches(6.4))
    add_caption(document, "Figura 3. Probabilidad condicional del plan objetivo por precio.")

    document.add_heading("Diseno, calidad y limitaciones", level=1)
    document.add_paragraph(
        "La semilla fija (20261205) permite reproducir las mismas 240 personas simuladas, "
        "1,920 tareas y 7,680 filas. En cada tarea se ofrecen tres perfiles distintos "
        "seleccionados del factorial de 36 combinaciones posibles, mas la opcion de no "
        "contratar. Los niveles de precio y atributos se manipulan deliberadamente; no hay "
        "registros de hogares, ubicaciones o transacciones reales."
    )
    limitation_rows = [
        ["Validez externa", "Los parametros de utilidad son inventados para la simulacion; no se generalizan a clientes reales."],
        ["Homogeneidad", "El modelo base supone preferencias medias comunes; no captura segmentos ni heterogeneidad individual."],
        ["Diseno", "El muestreo aleatorio de perfiles no replica necesariamente un diseno experimental optimizado."],
        ["Eleccion hipotetica", "El comportamiento simulado no incluye sesgo hipotetico, restricciones de presupuesto ni conducta observada."],
        ["Interpretacion", "Las DAP son cocientes de coeficientes y pueden ser inestables si el coeficiente de precio se acerca a cero."],
    ]
    add_table(document, ["Limitacion", "Implicacion"], limitation_rows)

    document.add_heading("Reproducibilidad y archivos", level=1)
    document.add_paragraph(
        "El script analisis_conjoint_energia.py crea el CSV, ajusta el modelo, produce las "
        "tres figuras y genera este informe. El dataset se entrega como "
        "dataset_sintetico_conjoint_energia.csv. Ambos archivos se incluyen junto con el DOCX; "
        "el codigo requiere Python 3.10 o posterior y los paquetes numpy, pandas, scipy, "
        "matplotlib y python-docx. Para reproducir, ejecutar: "
        "python analisis_conjoint_energia.py"
    )
    document.add_paragraph(
        "El script verifica la convergencia del ajuste y deja explicita la semilla. No realiza "
        "peticiones web ni depende de bases de datos externas."
    )
    document.add_heading("Conclusiones", level=1)
    document.add_paragraph(
        "La actividad demuestra la aplicacion del analisis conjoint a una decision de producto: "
        "las elecciones simuladas permiten estimar la importancia relativa del precio, la "
        "energia solar, las funciones digitales y la instalacion. Los resultados ilustran "
        "como traducir utilidades a DAP y comparar escenarios de precio. La conclusion "
        "sustantiva debe limitarse a este experimento sintetico; una recomendacion de mercado "
        "requeriria reclutar respondentes reales, revisar el diseno con expertos y validar "
        "las predicciones con decisiones observadas."
    )

    document.save(REPORT_PATH)


def main() -> None:
    data = generate_dataset()
    design = build_design_matrix(data)
    beta, covariance, estimates = fit_conditional_logit(data, design)
    wtp = willingness_to_pay(beta, covariance, estimates)
    sensitivity = predict_price_sensitivity(beta)
    figures = create_figures(data, estimates, wtp, sensitivity)
    create_report(data, estimates, wtp, figures, beta, sensitivity)

    print(f"Dataset: {DATA_PATH}")
    print(f"Informe: {REPORT_PATH}")
    print(f"Filas: {len(data)}; tareas: {data['choice_set_id'].nunique()}")
    print("Coeficientes:")
    print(estimates[["label", "coefficient", "ci_low", "ci_high", "p_value"]].to_string(index=False))
    print("DAP mensual:")
    print(wtp[["label", "wtp_mxn", "ci_low", "ci_high"]].to_string(index=False))
    print("Figuras:")
    for path in figures.values():
        print(path)


if __name__ == "__main__":
    main()
