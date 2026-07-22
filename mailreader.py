import os
import json
from datetime import datetime
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from transformers import pipeline

# SCOPES must be defined BEFORE any function that uses it — Python reads top to
# bottom, so this has to come before get_gmail_service() now, not after it.
SCOPES = ['https://www.googleapis.com/auth/gmail.modify']


def get_gmail_service():
    """
    Works in two environments with one function:
    - GitHub Actions (cloud): reads the token from the GMAIL_TOKEN secret,
      which arrives as an environment variable, since there's no persistent
      disk to keep token.json on between runs.
    - Local PC: falls back to reading token.json off disk, exactly like before,
      so you can still test this script locally before pushing to GitHub.
    """
    creds = None

    token_env = os.environ.get('GMAIL_TOKEN')
    if token_env:
        creds = Credentials.from_authorized_user_info(json.loads(token_env), SCOPES)
    elif os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            # Only works locally — GitHub Actions has no browser to complete this
            # login flow. The GMAIL_TOKEN secret must already exist before automating.
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        # Only save to disk locally — in GitHub Actions this file disappears
        # the moment the run ends anyway, so there's no point writing it there.
        if not token_env:
            with open('token.json', 'w') as token:
                token.write(creds.to_json())

    return build('gmail', 'v1', credentials=creds)


def fetch_todays_emails(service, max_results=20):
    results = service.users().messages().list(
        userId='me',
        q='is:unread -label:Priority/Jobs -label:Priority/Promo '
          '-label:Priority/Security -label:Priority/Shopping -label:Priority/Other',
        maxResults=max_results
    ).execute()
    messages = results.get('messages', [])

    emails = []
    for msg in messages:
        msg_data = service.users().messages().get(
            userId='me', id=msg['id'], format='metadata',
            metadataHeaders=['Subject', 'From']
        ).execute()
        headers = msg_data['payload']['headers']
        subject = next((h['value'] for h in headers if h['name'] == 'Subject'), '(no subject)')
        sender = next((h['value'] for h in headers if h['name'] == 'From'), '(unknown)')
        snippet = msg_data.get('snippet', '')
        emails.append({
            'id': msg['id'],
            'subject': subject,
            'from': sender,
            'snippet': snippet,
            'timestamp': int(msg_data['internalDate'])
        })
    return emails


# Loaded once, reused for every email
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

CATEGORIES = [
    "job or internship opportunity",
    "promotional marketing or course offer",
    "account security or verification notice",
    "online shopping order or review request",
    "general other"
]


def classify_email(subject, snippet):
    text = f"{subject}. {snippet}"
    result = classifier(text, CATEGORIES)
    return result['labels'][0], result['scores'][0]


def get_or_create_label(service, label_name):
    labels = service.users().labels().list(userId='me').execute().get('labels', [])
    for label in labels:
        if label['name'] == label_name:
            return label['id']
    new_label = service.users().labels().create(
        userId='me',
        body={'name': label_name, 'labelListVisibility': 'labelShow', 'messageListVisibility': 'show'}
    ).execute()
    return new_label['id']


def apply_label(service, msg_id, label_id):
    service.users().messages().modify(
        userId='me', id=msg_id,
        body={'addLabelIds': [label_id]}
    ).execute()


LABEL_MAP = {
    "job or internship opportunity": "Priority/Jobs",
    "promotional marketing or course offer": "Priority/Promo",
    "account security or verification notice": "Priority/Security",
    "online shopping order or review request": "Priority/Shopping",
    "general other": "Priority/Other"
}

priority = {
    "job or internship opportunity": 1,
    "promotional marketing or course offer": 2,
    "account security or verification notice": 3,
    "online shopping order or review request": 4,
    "general other": 99
}

if __name__ == '__main__':
    service = get_gmail_service()
    emails = fetch_todays_emails(service)

    for e in emails:
        e['category'], e['confidence'] = classify_email(e['subject'], e['snippet'])

    # Category first, then newest-first within each category
    emails.sort(key=lambda x: (priority.get(x['category'], 99), -x['timestamp']))

    label_cache = {}
    for e in emails:
        label_name = LABEL_MAP[e['category']]
        if label_name not in label_cache:
            label_cache[label_name] = get_or_create_label(service, label_name)
        apply_label(service, e['id'], label_cache[label_name])
        print(f"[{e['category'].upper()}] ({e['confidence']:.2f}) {e['subject']} — from {e['from']}")

    print(f"\nDone. {len(emails)} emails labeled.")