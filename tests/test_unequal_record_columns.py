import pytest

from nd2._util import convert_dict_of_lists_to_records


def test_unequal_record_columns():
    with pytest.raises(ValueError):
        convert_dict_of_lists_to_records({"time": [0, 1], "value": [3]})
    assert convert_dict_of_lists_to_records({"time": [0]}) == [{"time": 0}]
