"""A larger test must not admit trained identities or repeat source frames."""

from collections import Counter

import pytest

from tools.regional_experiments.extend_test import accept, eligible_rows


def test_candidate_split_and_group_isolation():
    rows = [dict(id='train', group_id='a', split='train'),
            dict(id='leak', group_id='a', split='regression_test'),
            dict(id='old', group_id='b', split='regression_test'),
            dict(id='new', group_id='c', split='regression_test'),
            dict(id='dev', group_id='d', split='dev')]
    assert [r['id'] for r in eligible_rows([rows[2]], rows)] == ['new']
    with pytest.raises(ValueError, match='overlaps'):
        eligible_rows([rows[1]], rows)


def test_admission_blocks_leakage_duplicates_and_overquota():
    counts, quotas, seen, groups = Counter(cis=1), {'cis': 2}, {'old'}, {'old-group'}
    row = {'region': 'cis', 'group_id': 'new-group', 'source_file_sha256': 'train-frame'}
    assert accept(row, counts, quotas, {'train-frame'}, seen, groups) == 'train_dev_full_frame'
    row['source_file_sha256'] = 'old'
    assert accept(row, counts, quotas, set(), seen, groups) == 'duplicate_test_identity'
    row['source_file_sha256'] = 'new'
    assert accept(row, counts, quotas, set(), seen, groups) == 'accepted'
    assert counts['cis'] == 2 and 'new' in seen and 'new-group' in groups
    assert accept(row, counts, quotas, set(), seen, groups) == 'quota_full'
