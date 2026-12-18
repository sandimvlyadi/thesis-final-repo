"""The consent text: the version in use, its contact from the server setting, and no draft wording."""

from __future__ import annotations

import re

import pytest

pytest.importorskip('streamlit')  # the app extra; CI runs without it

from validation import web


def test_contact_is_filled_in():
    text = web.consent_text('peneliti@example.org · 0800')
    assert '#### Kontak\npeneliti@example.org · 0800' in text
    assert web.CONTACT_MARK not in text


@pytest.mark.parametrize('contact', [None, '', '   '])
def test_no_text_without_a_contact(contact):
    with pytest.raises(web.ConsentError):
        web.consent_text(contact)


def test_current_text_has_no_draft_or_ethics_wording():
    text = web.consent_text('x').lower()
    assert web.CONSENT_VERSION == 'v1'
    assert not re.search(r'\bdraf|\betik|belum final|akan dilengkapi', text)
    assert 'paling lama 1 tahun' in text and '10 januari 2027' in text


def test_older_text_without_the_mark_needs_no_contact():
    assert 'Draf' in web.consent_text(None, 'draf-0')  # kept as it was, for answers agreed to it
