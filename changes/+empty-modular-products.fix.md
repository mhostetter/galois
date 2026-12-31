Fixed an `OverflowError` on NumPy 2.x when computing empty inner products over prime fields whose
characteristics exceed the range of `int64`.
