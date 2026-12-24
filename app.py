import streamlit as st

from credit_risk import ORDERED, load_model, predict_credit_risk

st.set_page_config(page_title="Credit risk prediction", page_icon=":material/account_balance:")


@st.cache_resource
def get_model():
    return load_model()


st.title("Credit risk prediction")
st.write("Estimate how likely a loan is to default.")

try:
    bundle = get_model()
except (FileNotFoundError, RuntimeError) as error:
    st.error(str(error), title="Model not available")
    st.stop()

defaults = bundle["defaults"]
options = bundle["options"]


def choice(label, column, values=None):
    values = values or options[column]
    return st.selectbox(label, values, index=values.index(defaults[column]),
                        format_func=lambda v: v.replace("_", " ") if column == "purpose" else v)


with st.form("loan"):
    left, right = st.columns(2)
    with left:
        st.subheader("Loan")
        loan_amnt = st.number_input("Loan amount ($)", 500, 40000, int(defaults["loan_amnt"]), step=500)
        term = st.segmented_control("Term", ORDERED["term"], default=defaults["term"], required=True)
        int_rate = st.number_input("Interest rate (%)", 5.0, 31.0, round(float(defaults["int_rate"]), 2), step=0.25)
        sub_grade = choice("Sub-grade", "sub_grade", ORDERED["sub_grade"])
        purpose = choice("Purpose", "purpose")
    with right:
        st.subheader("Applicant")
        annual_inc = st.number_input("Annual income ($)", 1000, 10_000_000, int(defaults["annual_inc"]), step=1000)
        dti = st.number_input("Debt-to-income ratio (%)", 0.0, 100.0, round(float(defaults["dti"]), 1), step=0.5)
        emp_length = choice("Employment length", "emp_length", ORDERED["emp_length"])
        home_ownership = choice("Home ownership", "home_ownership")
        addr_state = choice("State", "addr_state")
    with st.expander("Credit history"):
        a, b = st.columns(2)
        revol_util = a.number_input("Credit line used (%)", 0.0, 150.0, round(float(defaults["revol_util"]), 1), step=1.0)
        open_acc = a.number_input("Open accounts", 0, 100, int(defaults["open_acc"]))
        delinq_2yrs = b.number_input("Late payments, last 2 years", 0, 40, int(defaults["delinq_2yrs"]))
        inq_last_6mths = b.number_input("Credit inquiries, last 6 months", 0, 35, int(defaults["inq_last_6mths"]))
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    loan = defaults | {
        "loan_amnt": loan_amnt, "term": term, "int_rate": int_rate, "sub_grade": sub_grade,
        "grade": sub_grade[0], "purpose": purpose, "annual_inc": annual_inc, "dti": dti,
        "emp_length": emp_length, "home_ownership": home_ownership, "addr_state": addr_state,
        "revol_util": revol_util, "open_acc": open_acc, "delinq_2yrs": delinq_2yrs,
        "inq_last_6mths": inq_last_6mths,
    }
    result = predict_credit_risk(loan, bundle).iloc[0]
    threshold = bundle["threshold"]
    st.metric("Default probability", f"{result.default_probability:.1%}")
    if result.high_risk:
        st.error(f"At or above the {threshold:.0%} cut-off.", title="Higher risk", icon=":material/warning:")
    else:
        st.success(f"Below the {threshold:.0%} cut-off.", title="Lower risk", icon=":material/check_circle:")

st.caption(
    "Fields not shown here use the typical value from the training loans. "
    "Trained on LendingClub loans issued up to 2015. For learning only, not for real lending decisions."
)
