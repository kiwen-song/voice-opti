from voice_opti.cli import _create_parser


def test_calibrate_defaults_to_long_built_in_measurement_and_accepts_phone_validation() -> None:
    parser = _create_parser()

    args = parser.parse_args(
        [
            "calibrate",
            "--output",
            "12",
            "--built-in-mic",
            "14",
            "--phone-validation",
            "--phone-wav",
            "phone.wav",
        ]
    )

    assert args.sweep_seconds == 20.0
    assert args.repeats == 3
    assert args.verify_repeats == 2
    assert not hasattr(args, "headset_mic")
    assert args.phone_validation is True
    assert args.phone_wav.name == "phone.wav"
