# Reproduction check

The full computation was independently rerun from the same 320 MiB cached prefix on Linux x86-64, with Python 3.12.16 and CPU PyTorch 2.6.0. It included extraction, C++ simulation, 160 primary fits, 20 sensitivity fits, baseline estimation, paired resampling, screening, exact counts and figure generation. The prefix hash was checked before parsing. The rerun did not require another network transfer.

- 90 extracted switch sequences and 24 simulated sequences matched the original arrays.
- All 12 tests passed with the reconstructed data in place.
- All 14 regenerated CSV files matched the reference results byte for byte.
- The independent enumeration checked 2,548 weighted paths across six even lengths and two persistence values.

This check establishes computational reproducibility for the tested software stack. It is not an independent replication on a second switch or a claim that all CPU libraries produce the same files.

## Follow-up check of equality at the threshold

The test and file counts above describe the original run at d2f7569. The revised diagnostic compares the envelope and threshold in native cells or packets. With a gap of 32 records in the primary switch sample, one envelope reaches the threshold exactly at 2,400 cells. The reference maximum was 1,368 cells. The revised count is 3,013 ambiguous intervals and 11,186 with the envelope strictly below the threshold. All 718 hidden crossings are unchanged.

The new boundary test brings the total to 13 passing tests. Running diagnostic.py on the reconstructed data and comparing against the original results changed only the two related counts in reported/ambiguity.csv. The other 13 CSV files are byte-identical to the original version. No additional training was needed. The checksums below refer to the revised files.

## SHA-256 of the reference CSV files

~~~text
c4dd952dbe63a9f8df9768ea24c95cf70310d8ec3bae497b764c3bec251c28a0  reported/ambiguity.csv
65db8b8a98cf88b79380dfd6b40027f9a818de37d15ff138c4bb9e9c2336cae2  reported/bridge.csv
da8b135d78040ca1dc584b7301c6455cfceeb6bedf598457e67d54872c01eeb3  reported/events.csv
9d9844c5784660564e54c8d60ac9a986bfc2556fab6ffb0d24721a4cd32cf3fe  reported/joint.csv
1cbee12063faa0c23084e9124669006e591c5d08c68c1f92882796b1a1a5f33c  reported/models.csv
4b08e5d2a7df18ef7788a5d9292cb9a5d6f0b47aedd02c69da2eaebf26449b22  reported/paired.csv
9bc8063c025d552cabc0c939d8a159fdf0a462aac33a1d22d11f32c849dbdc9b  reported/per_run.csv
cfdd7c17a701177300ab36f5bee5d171846afa8e5000114a984e02b032cdc507  reported/scores.csv
450c0c89425b199794ec94bd8dbb344c4b34297c0f61ab52c7986990a8d46399  reported/screen.csv
55afca11ca1126a449de7639f248db655ea23f4a1f96d1c6b70744d1c7aa322c  reported/seed_mae.csv
7e086fcf4318feb363412a079c541bc22fb84cb04ba34f605c17bf9b2956746b  reported/sensitivity.csv
f3270346677a476eef49541b97baee5905a01d00f9eefede1baed55303381f03  reported/sensitivity_scores.csv
c642037689b5c2be185bfe751f896e3bbe0054d5c098e56dbc0e432e70de5441  reported/summary.csv
fae2fec07c61b8484018d2863741bdfd351cc4d43d3811d234e693e6d09dd848  reported/validation.csv
~~~
