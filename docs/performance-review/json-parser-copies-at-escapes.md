# The JSON parser copies the whole string at every escape

| | |
| --- | --- |
| Expected impact | Low for normal files, medium for very large strings |
| Confidence | Very high |
| Size of the change | Small |
| Affects | Requests with long strings that contain newlines or quotes, such as source files |

## Problem

The parser collects a string with escapes in an array. At each escape, it puts that array in a second variable and changes it there. The first variable still refers to the same array, so Swift copies all of it. The cost grows with the number of escapes times the length of the string.

## Where

`Sources/OIUProtocol/OrderedJSON.swift:499-536`: `var buffer = utf8 ?? []`, and later `utf8 = buffer`.

## Expected impact

Calculated:

- A string of 40 KB with 1,500 escapes copies about 30 MB, which takes a few milliseconds.
- A string of 400 KB with 12,000 escapes copies about 2.4 GB, which takes roughly 0.2 to 0.5 s.

## Possible solutions

1. **Use one array that is not optional, plus a flag** that says whether it is in use.
2. **Set `utf8 = nil` before changing `buffer`.** This is the smallest change.

**Risk.** Low. The fuzz tests cover the parser.

## How to measure

Parse one string of 400 KB with many `\n` escapes, before and after.

## Plans

[Remaining checks](../plans/remaining-checks.md) plans an optional comparison of `OrderedJSON` with yyjson. That is a measurement, and it does not fix this. Fix this first, or the comparison gives the wrong picture.
