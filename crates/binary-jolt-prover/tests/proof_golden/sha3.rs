//! The SHA3 Single proof-format pins and program modes for the proof corpus.
use super::fixtures::Golden;
use binary_jolt_verifier::{format::FORMAT_EPOCH, program::ProgramMode};

pub(super) const INPUT_LOOP_WHIR: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "1770914836d76537c96a9670074b582d0ab50d2e616a9f4d64f2e40053ae332c",
    sections: None,
};

pub(super) const INPUT_LOOP_TRANSPARENT: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "90ad00d020ecde8e833e34352bcb010f7fe3bd016726d5dbe9c4757469b96b4b",
    sections: None,
};

pub(super) const RECURSION_WHIR: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "fd497d34f460481b07fbb6d893e8fe646c11321c410061edc60138c4ad2558b4",
    sections: None,
};

pub(super) const RECURSION_TRANSPARENT: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "5789bb219a87ceeeef7d04c0fc5db5f02e0c8b079631883b790a21d7f7f0a930",
    sections: None,
};

pub(super) const LARGE_LOOP_WHIR: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "7144e721fff507e92bcbe4f2a19edf659793e5b791d881ba8da8474480b0239c",
    sections: None,
};

pub(super) const LARGE_LOOP_TRANSPARENT: Golden = Golden {
    mode: ProgramMode::Committed,
    proof: "51833d36961a668721e225bba07f50073667352d9df7c31b4f1844aa4055aba6",
    sections: None,
};

// The bytegate rewind restores FORMAT_EPOCH to select the corresponding proof.
const EPOCH_3_INPUT_LOOP_WHIR_PUBLIC: Golden = Golden {
    mode: ProgramMode::Public,
    proof: "e949453635870e73248bffa474a670035abe1fb0285369723dd356b92706de61",
    sections: Some(&[
        ("header", "cba07415407a5e6b"),
        ("bits_commitment", "ff1601c2cae4b036"),
        ("front_end_nonces", "a472a542ab69bd33"),
        ("spartan.outer", "97140b474cd1da5d"),
        ("router.slots", "e15c37de9de6cda5"),
        ("router.cycles", "36e575fbf12bbb9f"),
        ("memory.read", "d23a72b6aa9360fb"),
        ("memory.value", "4542ab444362d4a8"),
        ("memory.bytecode", "744e7e5fcf6b4391"),
        ("reduce.cycles", "5565ca07546c7d11"),
        ("opening", "8c3d1dd7ac53727f"),
    ]),
};

const EPOCH_4_INPUT_LOOP_WHIR_PUBLIC: Golden = Golden {
    mode: ProgramMode::Public,
    proof: "abd44f2ad28c57447002fc93446ea4b81a9e74eb3ee9f94b4089d480e9b534a9",
    sections: Some(&[
        ("header", "ca455cd2094f10e7"),
        ("bits_commitment", "ff1601c2cae4b036"),
        ("front_end_nonces", "8ea01f3b404ca4fb"),
        ("spartan.outer", "a54c461ad5444d9a"),
        ("router.slots", "fd80e9081fa77988"),
        ("router.cycles", "3859645150160f21"),
        ("memory.read", "26c17440fd6195b1"),
        ("memory.value", "598adf0fa5f0e55b"),
        ("memory.bytecode", "0cb37f392a148c0b"),
        ("reduce.cycles", "95420eb493176898"),
        ("opening", "a765aef041032300"),
    ]),
};

const EPOCH_5_INPUT_LOOP_WHIR_PUBLIC: Golden = Golden {
    mode: ProgramMode::Public,
    proof: "0159c3b085ea95295fc5aedc8f394eba59efef29ebf892a9a24abb4165a30cfe",
    sections: Some(&[
        ("proof.header", "725d61b33bedeade"),
        ("trace.commitment", "086a8393b7ef94be"),
        ("spartan.f2", "f0a0278e4372459c"),
        ("spartan.outer", "2028756409de5648"),
        ("router.slots", "bc4c32a9eace5a64"),
        ("router.cycles", "7e67987cf026fb98"),
        ("memory.read.phase", "280263b8515b99c4"),
        ("memory.read", "00fb0b629631babb"),
        ("memory.value", "2902711336091a00"),
        ("memory.bytecode", "a367e1167c0c674a"),
        ("reduce.cycles", "535063c81e08173e"),
        ("grind", "384b68fc9073f838"),
        ("computed", "f73457d65079007c"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "ead5732a55d49f6b"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "129fe356da76779b"),
        ("grind", "7c9fa136d4413fa6"),
        ("computed", "4e2c25354dc8ef4e"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "30116c4ea9547885"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "12bcdce018f6f3ed"),
        ("whir.leaves", "71b4ee623caaee57"),
        ("computed", "07d286d4106793ee"),
        ("grind", "d86e8112f3c4c444"),
        ("computed", "9594b73c6c61138c"),
        ("grind", "7c9fa136d4413fa6"),
        ("computed", "4bf9406339a64b52"),
        ("grind", "f0a0278e4372459c"),
    ]),
};

const EPOCH_1_INPUT_LOOP_WHIR_PUBLIC: Golden = Golden {
    mode: ProgramMode::Public,
    proof: "319cd0abcfe5a6466373f5c48d261ad342410b16b068c2145fed79ea6ee468e8",
    sections: Some(&[
        ("proof.header", "fd8f3b2f4090f2a3"),
        ("trace.commitment", "086a8393b7ef94be"),
        ("spartan.f2", "35e3a6176b50da27"),
        ("spartan.outer", "928a09d9dcb95102"),
        ("router.slots", "ad9cf78082d43c88"),
        ("router.cycles", "a82208171f40108f"),
        ("memory.read.phase", "7c9fa136d4413fa6"),
        ("memory.read", "875c582db85b3e22"),
        ("memory.value", "a6d2b3a374e7aa85"),
        ("memory.bytecode", "38e3b4df6d0e40de"),
        ("reduce.cycles", "e8ee3de569991176"),
        ("grind", "a2711478a8193e4e"),
        ("computed", "2dd08121b876f648"),
        ("grind", "f13ee6ed54ea2aae"),
        ("computed", "16f2471975f5bb0c"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "69cb3ecc526569f5"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "9a310414339457be"),
        ("grind", "7c9fa136d4413fa6"),
        ("computed", "922d59b3a9bc6f15"),
        ("grind", "7c9fa136d4413fa6"),
        ("computed", "27a0d77476fe7220"),
        ("whir.leaves", "71b4ee623caaee57"),
        ("computed", "655235842317efe6"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "6c56e237f1ab6fef"),
        ("grind", "af5570f5a1810b7a"),
        ("computed", "8be3ea5b4a2db802"),
        ("grind", "d86e8112f3c4c444"),
    ]),
};

pub(super) const INPUT_LOOP_WHIR_PUBLIC: Golden = match FORMAT_EPOCH {
    1 => EPOCH_1_INPUT_LOOP_WHIR_PUBLIC,
    3 => EPOCH_3_INPUT_LOOP_WHIR_PUBLIC,
    4 => EPOCH_4_INPUT_LOOP_WHIR_PUBLIC,
    _ => EPOCH_5_INPUT_LOOP_WHIR_PUBLIC,
};

pub(super) const INPUT_LOOP_TRANSPARENT_PUBLIC: Golden = Golden {
    mode: ProgramMode::Public,
    proof: "cbd3560b96901ef7bffe500b0bea5910f6741ca4019bb85de69ed6909249b9d2",
    sections: None,
};
