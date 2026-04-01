
import io
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import streamlit as st


st.set_page_config(page_title="Modelos de Saturação Percebida", layout="wide")
st.title("Teste de modelos para saturação percebida")
st.caption(
    "Compare o efeito da saturação do objeto, da luminância do fundo e do contraste objeto-fundo "
    "sobre a resposta perceptiva dos participantes."
)


# ----------------------------
# Funções auxiliares
# ----------------------------
def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=0)
    if sd == 0 or pd.isna(sd):
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / sd


def summarize_model(model, model_name: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Modelo": [model_name],
            "R2": [model.rsquared],
            "R2_ajustado": [model.rsquared_adj],
            "AIC": [model.aic],
            "BIC": [model.bic],
            "N": [int(model.nobs)],
        }
    )


def try_compare(full_model, reduced_model, removed_block: str) -> dict:
    out = {
        "Bloco removido": removed_block,
        "R2_completo": full_model.rsquared,
        "R2_reduzido": reduced_model.rsquared,
        "Delta_R2": full_model.rsquared - reduced_model.rsquared,
        "AIC_completo": full_model.aic,
        "AIC_reduzido": reduced_model.aic,
        "BIC_completo": full_model.bic,
        "BIC_reduzido": reduced_model.bic,
        "F": np.nan,
        "p": np.nan,
        "df_diff": np.nan,
    }
    try:
        f_val, p_val, df_diff = full_model.compare_f_test(reduced_model)
        out["F"] = f_val
        out["p"] = p_val
        out["df_diff"] = df_diff
    except Exception:
        pass
    return out


def build_formula(
    use_saturation: bool,
    use_background: bool,
    use_contrast: bool,
    include_color: bool,
    include_participant: bool,
    include_interactions: bool,
) -> str:
    terms = []

    if use_saturation:
        terms += ["S", "S2"]

    if use_background:
        terms += ["Lbg", "Lbg2"]

    if use_contrast:
        terms += ["Ctr", "Ctr2"]

    if include_color:
        terms += ["C(target_color)"]

    if include_participant:
        terms += ["C(participant)"]

    if include_interactions and include_color:
        if use_saturation:
            terms += ["S:C(target_color)"]
        if use_background:
            terms += ["Lbg:C(target_color)"]
        if use_contrast:
            terms += ["Ctr:C(target_color)"]

    rhs = " + ".join(terms) if terms else "1"
    return f"perceived_saturation ~ {rhs}"


def fit_model(df: pd.DataFrame, formula: str):
    return smf.ols(formula, data=df).fit()


def prepare_dataframe(
    df_in: pd.DataFrame,
    participant_col: str,
    color_col: str,
    response_col: str,
    sat_col: str,
    bg_lum_col: str | None,
    obj_lum_col: str | None,
    contrast_col: str | None,
) -> pd.DataFrame:
    df = df_in.copy()

    rename_map = {
        participant_col: "participant",
        color_col: "target_color",
        response_col: "perceived_saturation",
        sat_col: "physical_saturation",
    }

    if bg_lum_col:
        rename_map[bg_lum_col] = "background_luminance"
    if obj_lum_col:
        rename_map[obj_lum_col] = "object_luminance"
    if contrast_col:
        rename_map[contrast_col] = "contrast"

    df = df.rename(columns=rename_map)

    required = ["participant", "target_color", "perceived_saturation", "physical_saturation"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Coluna obrigatória ausente após renomeação: {col}")

    if "contrast" not in df.columns:
        if "background_luminance" in df.columns and "object_luminance" in df.columns:
            df["contrast"] = pd.to_numeric(df["object_luminance"], errors="coerce") - pd.to_numeric(
                df["background_luminance"], errors="coerce"
            )
        else:
            raise ValueError(
                "Forneça uma coluna de contraste OU as colunas de luminância do objeto e do fundo."
            )

    if "background_luminance" not in df.columns:
        raise ValueError("A coluna de luminância do fundo é necessária para testar o modelo com Lbg.")

    df["participant"] = df["participant"].astype(str)
    df["target_color"] = df["target_color"].astype(str)
    numeric_cols = [
        "perceived_saturation",
        "physical_saturation",
        "background_luminance",
        "contrast",
    ]
    if "object_luminance" in df.columns:
        numeric_cols.append("object_luminance")

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["participant", "target_color", "perceived_saturation", "physical_saturation",
                           "background_luminance", "contrast"]).copy()

    df["S"] = zscore(df["physical_saturation"])
    df["Lbg"] = zscore(df["background_luminance"])
    df["Ctr"] = zscore(df["contrast"])

    df["S2"] = df["S"] ** 2
    df["Lbg2"] = df["Lbg"] ** 2
    df["Ctr2"] = df["Ctr"] ** 2

    return df


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, data in sheets.items():
            data.to_excel(writer, index=False, sheet_name=name[:31])
    buffer.seek(0)
    return buffer.read()


# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.header("Entrada")
    uploaded = st.file_uploader("Carregue um CSV", type=["csv"])

    st.header("Modelagem")
    include_color = st.checkbox("Incluir cor do alvo", value=True)
    include_participant = st.checkbox("Controlar participante", value=True)
    include_interactions = st.checkbox("Incluir interações com cor", value=False)

    st.header("Comparações")
    run_full_suite = st.checkbox("Rodar comparação automática de modelos", value=True)


# ----------------------------
# Corpo
# ----------------------------
if uploaded is None:
    st.info(
        "Carregue um arquivo CSV contendo pelo menos: participante, cor, resposta percebida, "
        "saturação física, luminância do fundo, e contraste ou luminância do objeto."
    )
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Não consegui ler o CSV: {e}")
    st.stop()

st.subheader("Pré-visualização dos dados")
st.dataframe(raw.head(), use_container_width=True)

cols = list(raw.columns)
st.subheader("Mapeamento das colunas")

c1, c2, c3 = st.columns(3)
with c1:
    participant_col = st.selectbox("Participante", cols, index=0 if cols else None)
    color_col = st.selectbox("Cor do alvo", cols, index=min(1, len(cols)-1) if cols else None)
with c2:
    response_col = st.selectbox("Resposta perceptiva", cols, index=min(2, len(cols)-1) if cols else None)
    sat_col = st.selectbox("Saturação física", cols, index=min(3, len(cols)-1) if cols else None)
with c3:
    bg_lum_col = st.selectbox("Luminância do fundo", [""] + cols, index=0)
    obj_lum_col = st.selectbox("Luminância do objeto (opcional)", [""] + cols, index=0)
    contrast_col = st.selectbox("Contraste (opcional, se já existir)", [""] + cols, index=0)

if st.button("Rodar análise", type="primary"):
    try:
        df = prepare_dataframe(
            raw,
            participant_col=participant_col,
            color_col=color_col,
            response_col=response_col,
            sat_col=sat_col,
            bg_lum_col=bg_lum_col or None,
            obj_lum_col=obj_lum_col or None,
            contrast_col=contrast_col or None,
        )
    except Exception as e:
        st.error(str(e))
        st.stop()

    st.success("Dados preparados com sucesso.")

    st.subheader("Dados preparados")
    st.dataframe(df.head(), use_container_width=True)

    st.markdown(
        f"""
        **N observações:** {len(df)}  
        **N participantes:** {df['participant'].nunique()}  
        **Cores:** {', '.join(sorted(df['target_color'].unique()))}
        """
    )

    corr = df[["physical_saturation", "background_luminance", "contrast", "perceived_saturation"]].corr(numeric_only=True)
    st.subheader("Correlação entre variáveis")
    st.dataframe(corr.round(3), use_container_width=True)

    # Modelo completo
    full_formula = build_formula(
        use_saturation=True,
        use_background=True,
        use_contrast=True,
        include_color=include_color,
        include_participant=include_participant,
        include_interactions=include_interactions,
    )
    full_model = fit_model(df, full_formula)

    st.subheader("Modelo completo")
    st.code(full_formula, language="python")
    st.text(full_model.summary().as_text())

    sheets = {}
    model_table = summarize_model(full_model, "Completo")
    sheets["modelo_completo"] = model_table

    # Comparação automática
    if run_full_suite:
        model_s = fit_model(
            df,
            build_formula(
                use_saturation=True,
                use_background=False,
                use_contrast=False,
                include_color=include_color,
                include_participant=include_participant,
                include_interactions=False,
            ),
        )
        model_s_lbg = fit_model(
            df,
            build_formula(
                use_saturation=True,
                use_background=True,
                use_contrast=False,
                include_color=include_color,
                include_participant=include_participant,
                include_interactions=include_interactions,
            ),
        )
        model_s_ctr = fit_model(
            df,
            build_formula(
                use_saturation=True,
                use_background=False,
                use_contrast=True,
                include_color=include_color,
                include_participant=include_participant,
                include_interactions=include_interactions,
            ),
        )
        model_full_no_s = fit_model(
            df,
            build_formula(
                use_saturation=False,
                use_background=True,
                use_contrast=True,
                include_color=include_color,
                include_participant=include_participant,
                include_interactions=include_interactions,
            ),
        )
        model_full_no_lbg = fit_model(
            df,
            build_formula(
                use_saturation=True,
                use_background=False,
                use_contrast=True,
                include_color=include_color,
                include_participant=include_participant,
                include_interactions=include_interactions,
            ),
        )
        model_full_no_ctr = fit_model(
            df,
            build_formula(
                use_saturation=True,
                use_background=True,
                use_contrast=False,
                include_color=include_color,
                include_participant=include_participant,
                include_interactions=include_interactions,
            ),
        )

        comparison_models = pd.concat(
            [
                summarize_model(model_s, "Somente S"),
                summarize_model(model_s_lbg, "S + Lbg"),
                summarize_model(model_s_ctr, "S + Contraste"),
                summarize_model(full_model, "Completo"),
            ],
            ignore_index=True,
        ).sort_values(["R2", "AIC"], ascending=[False, True])

        st.subheader("Comparação entre modelos")
        st.dataframe(comparison_models.round(4), use_container_width=True)
        sheets["comparacao_modelos"] = comparison_models

        importance_df = pd.DataFrame(
            [
                try_compare(full_model, model_full_no_s, "Saturação do objeto"),
                try_compare(full_model, model_full_no_lbg, "Luminância do fundo"),
                try_compare(full_model, model_full_no_ctr, "Contraste objeto-fundo"),
            ]
        ).sort_values("Delta_R2", ascending=False)

        st.subheader("Importância relativa dos blocos")
        st.dataframe(importance_df.round(5), use_container_width=True)
        sheets["importancia_relativa"] = importance_df

        if len(importance_df):
            winner = importance_df.iloc[0]
            if winner["p"] < 0.05:
                st.success(
                    f"O bloco com maior contribuição foi **{winner['Bloco removido']}**, "
                    f"com ΔR² = {winner['Delta_R2']:.4f}."
                )
            else:
                st.warning(
                    "Nenhum dos blocos mostrou contribuição claramente robusta no teste de comparação "
                    "entre modelos. Confira colinearidade, tamanho amostral e distribuição dos dados."
                )

    st.subheader("Leitura sugerida")
    st.markdown(
        """
        - **R² maior** sugere melhor explicação da resposta.
        - **AIC/BIC menores** favorecem o modelo.
        - Em **Importância relativa**, o maior **ΔR²** indica o bloco cuja remoção mais prejudicou o ajuste.
        - Se todos os **p** forem altos, pode ser que **nenhum bloco tenha dominância clara**.
        - Se **Luminância do fundo** e **Contraste** competirem muito, isso pode refletir colinearidade estrutural.
        """
    )

    excel_bytes = to_excel_bytes(sheets)
    st.download_button(
        "Baixar resultados em Excel",
        data=excel_bytes,
        file_name="resultados_modelos_saturacao.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
