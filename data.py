import pandas as pd
import numpy as np


def load_training_data():
    """Load training data for the fake news detection model"""
    # Comprehensive dataset with diverse news headlines
    training_data = {
        'text': [
            # Real news examples
            "NASA announces successful Mars rover landing mission",
            "Federal Reserve raises interest rates by 0.25 percentage points",
            "Scientists discover new species of deep-sea creatures",
            "Olympic Games set to begin in Paris this summer",
            "Tech company reports quarterly earnings above expectations",
            "Hurricane warning issued for coastal regions",
            "Supreme Court hears arguments on landmark case",
            "Stock market closes higher after positive economic data",
            "University researchers develop new renewable energy technology",
            "Government announces infrastructure spending bill",
            "Climate change conference begins in Geneva",
            "Major airline announces new international routes",
            "Medical breakthrough in Alzheimer's research published",
            "Central bank maintains current monetary policy",
            "Earthquake strikes remote region, no casualties reported",
            "International trade agreement signed between countries",
            "New archaeological discoveries shed light on ancient civilization",
            "Sports team wins championship after decades-long drought",
            "Technology conference showcases latest innovations",
            "Environmental protection agency issues new regulations",

            # Fake news examples
            "Aliens confirmed to have built the Egyptian pyramids",
            "Miracle cure for all diseases discovered by local doctor",
            "Scientists prove Earth is actually flat using new evidence",
            "Celebrity secretly controlling world government from basement",
            "Drinking bleach cures coronavirus, experts claim",
            "Time travel machine invented by teenager in garage",
            "Vaccines contain microchips for government mind control",
            "Local man discovers fountain of youth in backyard",
            "Bigfoot captured on camera, government tries to hide truth",
            "Moon landing was filmed in Hollywood studio, insider reveals",
            "Eating pizza every day guaranteed to extend lifespan",
            "Secret society of lizard people runs major corporations",
            "Magnetic bracelets cure all forms of cancer instantly",
            "Ancient prophecy predicts world will end next Tuesday",
            "Scientists confirm chocolate is actually a vegetable",
            "Government admits to hiding existence of unicorns",
            "Local grandmother lifts car with superhuman strength",
            "Researchers discover humans only use 10% of brain capacity",
            "Miraculous weight loss pill makes you lose 50 pounds overnight",
            "Conspiracy theory proves birds aren't real, just government drones",
            "Essential oils cure every disease known to mankind",
            "Celebrity admits to being 200-year-old vampire",
            "Scientists create machine that turns water into gold",
            "Ancient aliens responsible for all human technology",
            "Homeopathic remedy reverses aging process completely"
        ],
        'label': [
            # Labels for real news (first 20)
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            'REAL',
            # Labels for fake news (next 25)
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE',
            'FAKE'
        ]
    }

    return pd.DataFrame(training_data)


def get_sample_headlines():
    """Get sample headlines for testing the model"""
    sample_headlines = [
        ("Breaking: Scientists develop new treatment for diabetes", "REAL"),
        ("Local woman claims she can speak to ghosts", "FAKE"),
        ("Stock market experiences volatility due to economic uncertainty",
         "REAL"),
        ("Miracle diet pill helps lose 30 pounds in one week", "FAKE"),
        ("Researchers publish study on climate change impacts", "REAL"),
        ("Ancient curse causes mysterious disappearances in small town",
         "FAKE"),
        ("Technology company announces layoffs amid economic downturn",
         "REAL"),
        ("Homemade remedy cures all forms of arthritis instantly", "FAKE"),
        ("International summit addresses global food security", "REAL"),
        ("Celebrity reveals secret to immortality in exclusive interview",
         "FAKE"),
        ("University study shows benefits of regular exercise", "REAL"),
        ("Government hiding evidence of alien contact for decades", "FAKE"),
        ("New archaeological find provides insights into ancient history",
         "REAL"),
        ("Magnetic therapy eliminates need for all medications", "FAKE"),
        ("Central bank adjusts monetary policy in response to inflation",
         "REAL")
    ]

    return sample_headlines


def get_news_categories():
    """Get different categories of news for classification"""
    categories = {
        'Politics': [
            "Congressional hearing on healthcare reform scheduled",
            "Political party announces new policy platform",
            "Election results show close race in swing states"
        ],
        'Science': [
            "Research team discovers potential cancer treatment",
            "Space mission launches to explore distant planet",
            "Clinical trial shows promising results for new drug"
        ],
        'Technology': [
            "Major tech company releases new smartphone model",
            "Cybersecurity breach affects millions of users",
            "Artificial intelligence breakthrough announced by researchers"
        ],
        'Health': [
            "Health officials recommend updated vaccination guidelines",
            "Study links diet to reduced risk of heart disease",
            "Medical device recall issued due to safety concerns"
        ],
        'Economics': [
            "Unemployment rate drops to lowest level in decade",
            "Trade negotiations continue between major economies",
            "Consumer spending increases despite economic uncertainty"
        ]
    }

    return categories
