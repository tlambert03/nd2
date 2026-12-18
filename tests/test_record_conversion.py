from nd2._util import convert_dict_of_lists_to_records, convert_records_to_dict_of_lists


def test_strip_nan_with_text_columns() -> None:
    records = [{"name": "start", "time": 0.0}, {"name": "stop"}]
    columns = convert_records_to_dict_of_lists(records)
    assert convert_dict_of_lists_to_records(columns, strip_nan=True) == records
