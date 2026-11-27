"""Sparse Chicago Case-Shiller NSA levels transcribed from original releases."""

import pandas as pd

# Publication date, Chicago NSA index level, source release.
RELEASES = (
    ("2014-12-30", 129.86, "https://press.spglobal.com/2014-12-30-S-P-Case-Shiller-National-Home-Price-Index-Pace-Eases-While-Eight-Cities-Show-Faster-Gains"),
    ("2015-06-30", 129.15, "https://press.spglobal.com/2015-06-30-Home-Price-Gains-Ease-in-April-According-to-the-S-P-Case-Shiller-Home-Price-Indices"),
    ("2015-12-29", 131.4, "https://press.spglobal.com/2015-12-29-Continued-Increases-in-Home-Prices-for-October-According-to-the-S-P-Case-Shiller-Home-Price-Indices"),
    ("2016-06-28", 132.97, "https://press.spglobal.com/2016-06-28-Home-Prices-Continue-Gains-In-April-According-To-The-S-P-Case-Shiller-Home-Price-Indices"),
    ("2016-12-27", 136.32, "https://press.spglobal.com/2016-12-27-The-S-P-CoreLogic-Case-Shiller-National-Index-Extends-New-High-As-Home-Price-Gains-Continue"),
    ("2017-06-27", 137.77, "https://press.spglobal.com/2017-06-27-The-S-P-CoreLogic-Case-Shiller-National-Home-Price-NSA-Index-Sets-Record-For-Five-Consecutive-Months"),
    ("2017-12-26", 140.45, "https://press.spglobal.com/2017-12-26-S-P-CoreLogic-Case-Shiller-National-Home-Price-NSA-Index-Continues-Steady-Gains-In-October"),
    ("2018-06-26", 141.79, "https://press.spglobal.com/2018-06-26-Home-Prices-Continue-Their-Upward-Trend-According-To-S-P-CoreLogic-Case-Shiller-Index"),
    ("2018-12-26", 144.56, "https://press.spglobal.com/2018-12-26-Phoenix-Replaces-Seattle-In-Top-Three-Cities-In-Annual-Gains-According-To-S-P-CoreLogic-Case-Shiller-Index"),
    ("2019-06-25", 144.28, "https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20190625-948971/948971_cshomeprice-release-0625.pdf"),
    ("2019-12-31", 145.1, "https://press.spglobal.com/2019-12-31-S-P-CoreLogic-Case-Shiller-Index-Shows-Annual-Home-Price-Gains-Increased-In-October"),
    ("2020-06-30", 146.07, "https://press.spglobal.com/2020-06-30-Annual-Home-Price-Gains-Remained-Steady-In-April-According-To-S-P-CoreLogic-Case-Shiller-Index"),
    ("2020-12-29", 153.88, "https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20201229-1288159/1288159_cshomeprice-release-1229.pdf"),
    ("2021-03-30", 154.89, "https://press.spglobal.com/2021-03-30-S-P-CoreLogic-Case-Shiller-Index-Reports-11-2-Annual-Home-Price-Gain-to-Start-2021"),
    ("2021-06-29", 160.29, "https://press.spglobal.com/2021-06-29-S-P-CoreLogic-Case-Shiller-Index-Shows-Annual-Home-Price-Gains-Surged-To-14-6-In-April"),
    ("2021-09-28", 168.1, "https://press.spglobal.com/2021-09-28-S-P-CoreLogic-Case-Shiller-Index-Reports-Record-High-19-7-Annual-Home-Price-Gain-In-July"),
    ("2021-12-28", 170.84, "https://press.spglobal.com/2021-12-28-S-P-CORELOGIC-CASE-SHILLER-INDEX-REPORTS-19-1-ANNUAL-HOME-PRICE-GAIN-IN-OCTOBER"),
    ("2022-03-29", 173.53, "https://press.spglobal.com/2022-03-29-S-P-CORELOGIC-CASE-SHILLER-INDEX-REPORTS-19-2-ANNUAL-HOME-PRICE-GAIN-TO-START-2022"),
    ("2022-06-28", 181.26, "https://press.spglobal.com/2022-06-28-S-P-CORELOGIC-CASE-SHILLER-INDEX-REPORTS-ANNUAL-HOME-PRICE-GAIN-OF-20-4"),
    ("2022-09-27", 188.96, "https://press.spglobal.com/2022-09-27-S-P-CORELOGIC-CASE-SHILLER-INDEX-CONTINUED-ITS-DECELERATION-IN-JULY"),
    ("2022-11-29", 186.87, "https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20221129-1458251/1458251_cshomeprice-release-1129.pdf"),
)


def published_hpi():
    """Carry the latest sampled release forward from the first of the next month."""
    released = pd.PeriodIndex([published for published, _, _ in RELEASES], freq="M") + 1
    levels = pd.Series([value for _, value, _ in RELEASES], index=released)
    months = pd.period_range("2015-01", "2022-12", freq="M")
    return levels.reindex(months, method="ffill")
