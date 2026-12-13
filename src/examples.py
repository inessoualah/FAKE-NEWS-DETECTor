"""
Demo examples for the live presentation.

All three texts were written for this project. They describe a FICTIONAL
province ("Port Halden") and fictional officials, so they are not real news
reports. Their purpose is to show HOW the model reacts to different writing
styles. The app does not store any expected answer: whatever the model
predicts is computed live when you click "Detect News".

Teaching idea behind the three examples:
  1. Wire-style report        - neutral, attributed, factual tone
  2. Sensational post         - clickbait, emotional, "watch the video" style
  3. The trap                 - an invented, unverified claim written in the
                                neutral wire style of example 1. It shows that
                                the model judges writing style, not truth.
"""

EXAMPLES = [
    {
        "key": "wire",
        "button": "Example 1 — Wire-style report",
        "title": "Wire-style report (fictional)",
        "teaching_point": "Neutral tone, named sources, attribution ('said on Tuesday', 'told reporters').",
        "text": (
            "Regional water authority announces summer restrictions after dry spring. "
            "The regional water authority of the fictional province of Port Halden said on Tuesday "
            "it would limit garden irrigation to two evenings a week from June 1, after reservoir "
            "levels fell to 61 percent of capacity following the driest spring in eleven years. "
            "\"These measures are temporary and proportionate,\" authority spokeswoman Clara Mendes "
            "told reporters at a news conference, adding that drinking water supplies were not at risk. "
            "The authority said households that break the rules could face fines of up to 200 euros, "
            "although officials would issue warnings first. Farmers' associations said in a statement "
            "that they supported the plan but asked the provincial government for compensation if crop "
            "irrigation was also reduced later in the summer. The provincial environment minister is "
            "expected to present a long-term water strategy to parliament on Thursday, a government "
            "official said, speaking on condition of anonymity because the plan had not yet been made public."
        ),
    },
    {
        "key": "sensational",
        "button": "Example 2 — Sensational post",
        "title": "Sensational post (fictional)",
        "teaching_point": "Clickbait headline, emotional language, no verifiable source, 'watch the video'.",
        "text": (
            "BREAKING: They Are HIDING The Truth About Your Tap Water – Watch The Video Before It's Deleted! "
            "You won't believe what we just found out. The so-called \"experts\" don't want you to know this, "
            "but the water coming out of your kitchen tap is being secretly treated with a chemical that makes "
            "people tired and easy to control. Just watch the video below and see for yourself. The mainstream "
            "media won't touch this story, of course, because they're in on it. Why isn't anyone asking "
            "questions? It's obvious what's going on here, folks. A brave insider who doesn't want to be named "
            "says the whole thing has been planned for years and the elites are laughing at all of us. Share "
            "this everywhere before they take it down! Wake up, America. Read more and watch the full shocking "
            "video here. If you still trust the government after this, you just haven't been paying attention."
        ),
    },
    {
        "key": "trap",
        "button": "Example 3 — The trap",
        "title": "The trap: invented claim, neutral style (fictional)",
        "teaching_point": ("An unverified, made-up claim (a water additive that boosts memory by 40%) "
                           "written in a neutral news-agency style. Watch what the model says."),
        "text": (
            "Health ministry confirms tap water additive improves memory, officials say. "
            "The health ministry of the fictional province of Port Halden said on Wednesday that a mineral "
            "added to public drinking water since January had improved residents' memory test scores by "
            "40 percent, according to a ministry statement. \"The results exceeded our expectations,\" deputy "
            "health minister Daniel Okafor told reporters in the provincial capital, adding that the programme "
            "would be extended to three neighbouring regions next year. The ministry said the findings were "
            "based on tests carried out on 1,200 volunteers between February and October. Opposition lawmakers "
            "said on Thursday they had asked the ministry to publish the full data before the programme was "
            "expanded. A ministry spokesman said the report would be released in December, declining to "
            "comment further on the timing."
        ),
    },
]
