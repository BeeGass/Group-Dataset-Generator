---
license: mit
task_categories:
- text-generation
language:
- en
tags:
- mathematics
- group-theory
- permutations
- symbolic-reasoning
- algebra
- sequence-modeling
- state-space-models
- computational-complexity
pretty_name: Group Theory Collection
size_categories:
- 10M<n<100M
configs:
- config_name: s3
  data_files:
    - split: train
      path: data/s3/train/*.arrow
    - split: test
      path: data/s3/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: s4
  data_files:
    - split: train
      path: data/s4/train/*.arrow
    - split: test
      path: data/s4/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: s5
  data_files:
    - split: train
      path: data/s5/train/*.arrow
    - split: test
      path: data/s5/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: s6
  data_files:
    - split: train
      path: data/s6/train/*.arrow
    - split: test
      path: data/s6/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: s7
  data_files:
    - split: train
      path: data/s7/train/*.arrow
    - split: test
      path: data/s7/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: s8
  data_files:
    - split: train
      path: data/s8/train/*.arrow
    - split: test
      path: data/s8/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: s9
  data_files:
    - split: train
      path: data/s9/train/*.arrow
    - split: test
      path: data/s9/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: a3
  data_files:
    - split: train
      path: data/a3/train/*.arrow
    - split: test
      path: data/a3/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: a4
  data_files:
    - split: train
      path: data/a4/train/*.arrow
    - split: test
      path: data/a4/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: a5
  data_files:
    - split: train
      path: data/a5/train/*.arrow
    - split: test
      path: data/a5/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: a6
  data_files:
    - split: train
      path: data/a6/train/*.arrow
    - split: test
      path: data/a6/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: a7
  data_files:
    - split: train
      path: data/a7/train/*.arrow
    - split: test
      path: data/a7/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: a8
  data_files:
    - split: train
      path: data/a8/train/*.arrow
    - split: test
      path: data/a8/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: a9
  data_files:
    - split: train
      path: data/a9/train/*.arrow
    - split: test
      path: data/a9/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c2
  data_files:
    - split: train
      path: data/c2/train/*.arrow
    - split: test
      path: data/c2/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c3
  data_files:
    - split: train
      path: data/c3/train/*.arrow
    - split: test
      path: data/c3/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c4
  data_files:
    - split: train
      path: data/c4/train/*.arrow
    - split: test
      path: data/c4/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c5
  data_files:
    - split: train
      path: data/c5/train/*.arrow
    - split: test
      path: data/c5/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c6
  data_files:
    - split: train
      path: data/c6/train/*.arrow
    - split: test
      path: data/c6/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c7
  data_files:
    - split: train
      path: data/c7/train/*.arrow
    - split: test
      path: data/c7/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c8
  data_files:
    - split: train
      path: data/c8/train/*.arrow
    - split: test
      path: data/c8/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c9
  data_files:
    - split: train
      path: data/c9/train/*.arrow
    - split: test
      path: data/c9/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c10
  data_files:
    - split: train
      path: data/c10/train/*.arrow
    - split: test
      path: data/c10/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c11
  data_files:
    - split: train
      path: data/c11/train/*.arrow
    - split: test
      path: data/c11/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c12
  data_files:
    - split: train
      path: data/c12/train/*.arrow
    - split: test
      path: data/c12/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c13
  data_files:
    - split: train
      path: data/c13/train/*.arrow
    - split: test
      path: data/c13/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c14
  data_files:
    - split: train
      path: data/c14/train/*.arrow
    - split: test
      path: data/c14/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c15
  data_files:
    - split: train
      path: data/c15/train/*.arrow
    - split: test
      path: data/c15/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c16
  data_files:
    - split: train
      path: data/c16/train/*.arrow
    - split: test
      path: data/c16/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c17
  data_files:
    - split: train
      path: data/c17/train/*.arrow
    - split: test
      path: data/c17/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c18
  data_files:
    - split: train
      path: data/c18/train/*.arrow
    - split: test
      path: data/c18/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c19
  data_files:
    - split: train
      path: data/c19/train/*.arrow
    - split: test
      path: data/c19/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c20
  data_files:
    - split: train
      path: data/c20/train/*.arrow
    - split: test
      path: data/c20/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c21
  data_files:
    - split: train
      path: data/c21/train/*.arrow
    - split: test
      path: data/c21/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c22
  data_files:
    - split: train
      path: data/c22/train/*.arrow
    - split: test
      path: data/c22/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c23
  data_files:
    - split: train
      path: data/c23/train/*.arrow
    - split: test
      path: data/c23/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c24
  data_files:
    - split: train
      path: data/c24/train/*.arrow
    - split: test
      path: data/c24/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c25
  data_files:
    - split: train
      path: data/c25/train/*.arrow
    - split: test
      path: data/c25/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c26
  data_files:
    - split: train
      path: data/c26/train/*.arrow
    - split: test
      path: data/c26/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c27
  data_files:
    - split: train
      path: data/c27/train/*.arrow
    - split: test
      path: data/c27/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c28
  data_files:
    - split: train
      path: data/c28/train/*.arrow
    - split: test
      path: data/c28/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c29
  data_files:
    - split: train
      path: data/c29/train/*.arrow
    - split: test
      path: data/c29/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: c30
  data_files:
    - split: train
      path: data/c30/train/*.arrow
    - split: test
      path: data/c30/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d3
  data_files:
    - split: train
      path: data/d3/train/*.arrow
    - split: test
      path: data/d3/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d4
  data_files:
    - split: train
      path: data/d4/train/*.arrow
    - split: test
      path: data/d4/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d5
  data_files:
    - split: train
      path: data/d5/train/*.arrow
    - split: test
      path: data/d5/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d6
  data_files:
    - split: train
      path: data/d6/train/*.arrow
    - split: test
      path: data/d6/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d7
  data_files:
    - split: train
      path: data/d7/train/*.arrow
    - split: test
      path: data/d7/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d8
  data_files:
    - split: train
      path: data/d8/train/*.arrow
    - split: test
      path: data/d8/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d9
  data_files:
    - split: train
      path: data/d9/train/*.arrow
    - split: test
      path: data/d9/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d10
  data_files:
    - split: train
      path: data/d10/train/*.arrow
    - split: test
      path: data/d10/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d11
  data_files:
    - split: train
      path: data/d11/train/*.arrow
    - split: test
      path: data/d11/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d12
  data_files:
    - split: train
      path: data/d12/train/*.arrow
    - split: test
      path: data/d12/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d13
  data_files:
    - split: train
      path: data/d13/train/*.arrow
    - split: test
      path: data/d13/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d14
  data_files:
    - split: train
      path: data/d14/train/*.arrow
    - split: test
      path: data/d14/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d15
  data_files:
    - split: train
      path: data/d15/train/*.arrow
    - split: test
      path: data/d15/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d16
  data_files:
    - split: train
      path: data/d16/train/*.arrow
    - split: test
      path: data/d16/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d17
  data_files:
    - split: train
      path: data/d17/train/*.arrow
    - split: test
      path: data/d17/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d18
  data_files:
    - split: train
      path: data/d18/train/*.arrow
    - split: test
      path: data/d18/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d19
  data_files:
    - split: train
      path: data/d19/train/*.arrow
    - split: test
      path: data/d19/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: d20
  data_files:
    - split: train
      path: data/d20/train/*.arrow
    - split: test
      path: data/d20/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: q8
  data_files:
    - split: train
      path: data/q8/train/*.arrow
    - split: test
      path: data/q8/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: q16
  data_files:
    - split: train
      path: data/q16/train/*.arrow
    - split: test
      path: data/q16/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: q32
  data_files:
    - split: train
      path: data/q32/train/*.arrow
    - split: test
      path: data/q32/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: f20
  data_files:
    - split: train
      path: data/f20/train/*.arrow
    - split: test
      path: data/f20/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: f21
  data_files:
    - split: train
      path: data/f21/train/*.arrow
    - split: test
      path: data/f21/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: v4
  data_files:
    - split: train
      path: data/v4/train/*.arrow
    - split: test
      path: data/v4/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z2_1
  data_files:
    - split: train
      path: data/z2_1/train/*.arrow
    - split: test
      path: data/z2_1/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z2_2
  data_files:
    - split: train
      path: data/z2_2/train/*.arrow
    - split: test
      path: data/z2_2/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z2_3
  data_files:
    - split: train
      path: data/z2_3/train/*.arrow
    - split: test
      path: data/z2_3/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z2_4
  data_files:
    - split: train
      path: data/z2_4/train/*.arrow
    - split: test
      path: data/z2_4/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z2_5
  data_files:
    - split: train
      path: data/z2_5/train/*.arrow
    - split: test
      path: data/z2_5/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z3_1
  data_files:
    - split: train
      path: data/z3_1/train/*.arrow
    - split: test
      path: data/z3_1/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z3_2
  data_files:
    - split: train
      path: data/z3_2/train/*.arrow
    - split: test
      path: data/z3_2/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z3_3
  data_files:
    - split: train
      path: data/z3_3/train/*.arrow
    - split: test
      path: data/z3_3/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z3_4
  data_files:
    - split: train
      path: data/z3_4/train/*.arrow
    - split: test
      path: data/z3_4/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z5_1
  data_files:
    - split: train
      path: data/z5_1/train/*.arrow
    - split: test
      path: data/z5_1/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z5_2
  data_files:
    - split: train
      path: data/z5_2/train/*.arrow
    - split: test
      path: data/z5_2/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z5_3
  data_files:
    - split: train
      path: data/z5_3/train/*.arrow
    - split: test
      path: data/z5_3/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: z5_4
  data_files:
    - split: train
      path: data/z5_4/train/*.arrow
    - split: test
      path: data/z5_4/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl2_2
  data_files:
    - split: train
      path: data/psl2_2/train/*.arrow
    - split: test
      path: data/psl2_2/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl2_3
  data_files:
    - split: train
      path: data/psl2_3/train/*.arrow
    - split: test
      path: data/psl2_3/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl2_4
  data_files:
    - split: train
      path: data/psl2_4/train/*.arrow
    - split: test
      path: data/psl2_4/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl2_5
  data_files:
    - split: train
      path: data/psl2_5/train/*.arrow
    - split: test
      path: data/psl2_5/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl2_7
  data_files:
    - split: train
      path: data/psl2_7/train/*.arrow
    - split: test
      path: data/psl2_7/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl2_8
  data_files:
    - split: train
      path: data/psl2_8/train/*.arrow
    - split: test
      path: data/psl2_8/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl2_9
  data_files:
    - split: train
      path: data/psl2_9/train/*.arrow
    - split: test
      path: data/psl2_9/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl2_11
  data_files:
    - split: train
      path: data/psl2_11/train/*.arrow
    - split: test
      path: data/psl2_11/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl3_2
  data_files:
    - split: train
      path: data/psl3_2/train/*.arrow
    - split: test
      path: data/psl3_2/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl3_3
  data_files:
    - split: train
      path: data/psl3_3/train/*.arrow
    - split: test
      path: data/psl3_3/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl3_4
  data_files:
    - split: train
      path: data/psl3_4/train/*.arrow
    - split: test
      path: data/psl3_4/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: psl3_5
  data_files:
    - split: train
      path: data/psl3_5/train/*.arrow
    - split: test
      path: data/psl3_5/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: m11
  data_files:
    - split: train
      path: data/m11/train/*.arrow
    - split: test
      path: data/m11/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
- config_name: m12
  data_files:
    - split: train
      path: data/m12/train/*.arrow
    - split: test
      path: data/m12/test/*.arrow
  features:
    - name: input_sequence
      dtype: string
    - name: target
      dtype: string
    - name: sequence_length
      dtype: int64
    - name: group_degree
      dtype: int64
    - name: group_order
      dtype: int64
    - name: group_type
      dtype: string
---

# Group Theory Collection

A comprehensive collection of permutation composition datasets for various mathematical groups, organized by computational complexity classes. This dataset is designed for studying the "Illusion of State" phenomenon in state-space models and transformer architectures.

> **Erratum.** Seven configs do not contain the group their name claims. Four
> PSL configs — `psl2_4`, `psl2_8`, `psl2_9` and `psl3_4` — hold proper
> subgroups and must be excluded from any TC⁰-versus-NC¹ comparison. Three
> quaternion configs — `q8`, `q16`, `q32` — hold dihedral groups (the TC⁰
> label survives, the family label does not). See the erratum sections below.

## Overview

This dataset provides 94 individual permutation group datasets spanning 10 different group families, systematically organized to facilitate research on the computational boundaries between solvable and non-solvable groups. The organization reflects the fundamental distinction between TC⁰-computable (solvable groups) and NC¹-complete (non-solvable groups) problems.

### Research Motivation

Recent theoretical work demonstrates that TC⁰ models, including Transformers and standard State-Space Models (SSMs), cannot solve NC¹-complete problems such as composing permutations in non-solvable groups. This dataset enables researchers to:

- Empirically verify theoretical computational complexity boundaries
- Study the "Illusion of State" phenomenon in neural architectures
- Benchmark mathematical reasoning capabilities of sequence models
- Investigate generalization patterns across different group structures
- Analyze the relationship between model architecture and algebraic computation

## Dataset Structure

The dataset is organized in three complementary ways to support different research approaches:

### 1. Flat Organization (data/)
All 94 individual group datasets are available for direct access in a flat structure, facilitating straightforward loading and comparison across groups.

### 2. TC⁰ Complexity Class (TC0/)
Contains 72 solvable groups that can theoretically be computed by constant-depth threshold circuits. These groups serve as positive controls where current neural architectures should succeed.

### 3. NC¹ Complexity Class (NC1/)
Contains 22 non-solvable groups requiring logarithmic-depth circuits for computation. These groups represent problems that are provably beyond the computational capacity of TC⁰ models.

> **The `TC0/` and `NC1/` trees are slated for removal.** They duplicate
> `data/` exactly — 16.99 GB of byte-identical copies of paths already under
> `data/` — and are present and usable today, but should not be built on.
> When they are removed, `load_dataset(..., data_dir="TC0/...")` and
> `data_dir="NC1/..."` stop working. `load_dataset(name=...)` and
> `data_dir="data/..."` are unaffected, because the `configs:` block only
> ever references `data/`. Class membership is enumerated in the Group
> Inventory tables below, and will additionally be carried as a
> `complexity_class` field in each `metadata.json` once the dataset is
> regenerated; this revision does not carry that field yet.

## Decoding element indices

`input_sequence` and `target` are indices into the group's permutation table.
`load_dataset` does not carry that table, so fetch it alongside the split:

```python
import json
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import numpy as np

GROUP = "s5"
ds = load_dataset("BeeGass/Group-Theory-Collection", name=GROUP, split="test")

meta_path = hf_hub_download(
    "BeeGass/Group-Theory-Collection",
    f"data/{GROUP}/metadata.json",
    repo_type="dataset",
)
meta = json.load(open(meta_path))
perms = {int(k): np.array(v) for k, v in meta["permutation_map"].items()}

row = ds[0]
result = np.arange(meta["group_degree"])
for i in row["input_sequence"].split():
    result = result[perms[int(i)]]
assert np.array_equal(result, perms[int(row["target"])])
```

Every group directory has a `metadata.json` carrying `permutation_map`,
`group_order`, `group_degree`, and the group parameters.

## Usage

### Basic Loading

```python
from datasets import load_dataset

# Load specific group datasets using config names
s5_data = load_dataset("BeeGass/Group-Theory-Collection", name="s5")
a4_data = load_dataset("BeeGass/Group-Theory-Collection", name="a4")
m11_data = load_dataset("BeeGass/Group-Theory-Collection", name="m11")

# Alternative: Load from data directories
s5_data = load_dataset("BeeGass/Group-Theory-Collection", data_dir="data/s5")

# The TC0/ and NC1/ trees below are slated for removal - see the note under
# "Dataset Structure". name=... and data_dir="data/..." are the durable routes.
tc0_cyclic = load_dataset("BeeGass/Group-Theory-Collection", data_dir="TC0/c10")
nc1_symmetric = load_dataset("BeeGass/Group-Theory-Collection", data_dir="NC1/s7")

# Access train/test splits
train_data = s5_data["train"]
test_data = s5_data["test"]
```

### Data Format

Each example contains the following fields:

```python
{
    'input_sequence': "123 456 789 ...",             # Space-separated permutation IDs (variable length)
    'target': "234",                                  # Result of composition as string
    'sequence_length': 512,                           # Length of input sequence (varies from 3 to 1024)
    'group_degree': 7,                                # Degree of the permutation group (e.g., S7 acts on 7 elements)
    'group_order': 5040,                              # Order (size) of the group (e.g., |S7| = 7!)
    'group_type': "symmetric"                         # Type of the group
}
```

Note: Sequences contain a variable number of permutation IDs (uniformly distributed between 3 and 1024). The provided target is the composition of all permutations in the input sequence.

### Working with Different Sequence Lengths

The dataset already contains sequences of varying lengths (3 to 1024). You can filter or analyze based on sequence length:

```python
# Load full dataset
dataset = load_dataset("BeeGass/Group-Theory-Collection", name="s5")

# Example: Filter for specific sequence lengths
short_sequences = dataset['train'].filter(lambda x: x['sequence_length'] <= 32)
medium_sequences = dataset['train'].filter(lambda x: 32 < x['sequence_length'] <= 256)
long_sequences = dataset['train'].filter(lambda x: x['sequence_length'] > 256)

# Analyze sequence length distribution
import numpy as np
lengths = np.array(dataset['train']['sequence_length'])
print(f"Min length: {lengths.min()}, Max length: {lengths.max()}")
print(f"Mean length: {lengths.mean():.1f}, Std: {lengths.std():.1f}")
```

## Group Inventory

> **Correction.** Earlier revisions of this card headlined a 58 / 36 split.
> The correct split is 72 / 22, which is what the enumerated tables below
> have always shown and what the published file counts confirm: 576 files
> under `TC0/` and 176 under `NC1/`, at 8 files per group.

### TC⁰ Groups (Solvable) - 72 Groups

| Group Family | Groups | Orders | Mathematical Properties |
|--------------|--------|--------|------------------------|
| Symmetric | S3, S4 | 6, 24 | Solvable for n ≤ 4 |
| Alternating | A3, A4 | 3, 12 | Solvable for n ≤ 4 |
| Cyclic | C2-C30 (all) | 2-30 | Abelian groups |
| Dihedral | D3-D20 (all) | 6-40 | Symmetries of regular polygons |
| Klein | V4 | 4 | Smallest non-cyclic abelian group (isomorphic to Z₂²) |
| Quaternion | Q8, Q16, Q32 | 8, 16, 32 | Non-abelian 2-groups; all three are defective as published, see Erratum below |
| Elementary Abelian | Z2^[1-5], Z3^[1-4], Z5^[1-4] | Various | Direct products of cyclic groups |
| Frobenius | F20, F21 | 20, 21 | Transitive permutation groups |
| Projective Special Linear | PSL(2,2), PSL(2,3) | 6, 12 | Solvable PSL groups |

### NC¹ Groups (Non-Solvable) - 22 Groups

| Group Family | Groups | Orders | Mathematical Properties |
|--------------|--------|--------|------------------------|
| Symmetric | S5, S6, S7, S8, S9 | 120-362,880 | Non-solvable for n ≥ 5 |
| Alternating | A5, A6, A7, A8, A9 | 60-181,440 | Simple groups for n ≥ 5 |
| Projective Special Linear | PSL(2,4), PSL(2,5), PSL(2,7), PSL(2,8), PSL(2,9), PSL(2,11), PSL(3,2), PSL(3,3), PSL(3,4), PSL(3,5) | Various | Simple groups (PSL(2,4) ≅ A5) |
| Mathieu | M11, M12 | 7,920, 95,040 | Sporadic simple groups |

## Erratum: four PSL configs are defective in this revision

`psl2_4`, `psl2_8`, `psl2_9` and `psl3_4` do not contain the group their name
claims. The generator built these groups from elementary matrices with
prime-field coefficients, which over GF(p^n) with n > 1 generate only a proper
subgroup.

| config | should be | actually contains |
|---|---|---|
| `psl2_4` | PSL(2,4), order 60 | a **solvable** group of order 10 |
| `psl2_8` | PSL(2,8), order 504 | a **solvable** group of order 18 |
| `psl2_9` | PSL(2,9), order 360 | A5, order 60 |
| `psl3_4` | PSL(3,4), order 20160 | PSL(2,7), order 168 |

**If you are using this dataset for a TC⁰-versus-NC¹ comparison, exclude these
four.** Two of them are solvable groups labelled non-solvable, and `psl2_4` acts
on 5 points, so it falls in the degree-matched cohort against S5 and A5. The
other two are non-solvable but duplicate `a5` and `psl2_7`, adding no new
information.

The order each config actually contains is readable from its own
`metadata.json`, which is where the right-hand column above comes from.

All PSL configs with prime q — `psl2_2`, `psl2_3`, `psl2_5`, `psl2_7`,
`psl2_11`, `psl3_2`, `psl3_3`, `psl3_5` — were never affected and are correct.

## Erratum: three quaternion configs are dihedral in this revision

`q8`, `q16` and `q32` do not contain generalized quaternion groups. The
generator dropped the b^2 = a^(2^(k-2)) relation — every a^i b element it
built squares to the identity — so the enumerated group satisfies the
dihedral presentation instead:

| config | should be | actually contains |
|---|---|---|
| `q8` | Q8, order 8 — exactly one involution | D4, order 8 — five involutions, regular representation |
| `q16` | Q16, order 16 — exactly one involution | D8, order 16 — nine involutions, regular representation |
| `q32` | Q32, order 32 — exactly one involution | D16, order 32 — seventeen involutions, regular representation |

Orders, degrees and every row's target are internally consistent, and dihedral
2-groups are solvable, so the TC⁰ placement still holds. But every
"quaternion" conclusion drawn from this revision is really about dihedral
groups, and the three configs duplicate `d4`, `d8` and `d16` abstractly (in
the regular rather than natural representation). You can verify this from the
data alone: count the elements p of `q8`'s `permutation_map` with p[p] =
identity — there are five involutions, where Q8 must have exactly one.

In total 87 of the 94 configs are correct as labelled: the four PSL configs
above and the three quaternion configs are not.

## Isomorphic duplicates

Some configs name the same group twice. `psl3_2` and `psl2_7` are the same
permutation group with the same element indexing (PSL(3,2) is constructed by
delegation to PSL(2,7)); `a5` and `psl2_4` are the same subgroup of Sym(5)
with different element indexings; `a3`/`c3`/`z3_1`, `a4`/`psl2_3`,
`d3`/`s3`/`psl2_2`, `v4`/`z2_2`, `c2`/`z2_1` and `c5`/`z5_1` likewise
coincide. Abstractly (with different actions), PSL(2,4) = PSL(2,5) = A5 and
PSL(2,9) = A6, so the 22 non-solvable configs realise 18 distinct abstract
groups. Distinct actions are distinct datapoints by design, but any per-class
average or degree-matched comparison should dedupe these clusters rather than
weight a group by how many names it carries.

## Technical Specifications

### Permutation Representation
- Each permutation is assigned a unique integer identifier within its group
- Mappings between IDs and permutation arrays are consistent across train/test splits
- Permutation composition is defined below; the last element listed acts on the point first

### Dataset Statistics
- **Train/Test Split**: 100,000 train and 20,000 test examples for every group (earlier revisions described this as an 80/20 ratio)
- **Sequence Lengths**: Variable lengths from 3 to 1024 permutations per example
- **File Format**: Apache Arrow for efficient data loading and memory mapping
- **Total Size**: Varies by group order and maximum sequence length

### Composition Convention

For an input sequence [p₁, p₂, p₃] the target is:

- **Mathematical notation:** p₁ ∘ p₂ ∘ p₃
- **Operational reading:** result(x) = p₁(p₂(p₃(x))) — **the last element listed acts on the point first**

Permutations are stored in one-line notation, so `p[i]` is the image of `i`:

```python
result = np.arange(degree)
for i in input_sequence.split():
    result = result[permutation_map[i]]
```

**Worked example** in S₃ with a = [1,2,0] = (0 1 2) and b = [1,0,2] = (0 1):

| sequence | result | cycle notation |
|---|---|---|
| `[a, b]` | `[2,1,0]` | (0 2) |
| `[b, a]` | `[0,2,1]` | (1 2) |

These differ, so the example distinguishes this convention from its reverse.
Checking the first: b(0) = 1, then a(1) = 2, giving result(0) = 2.

> **Correction.** Revisions of this card before 2026-08-07 described the
> opposite order, in both its composition formula and its operational gloss
> ("First apply p₁"). That was wrong. The data was always correct and is
> unchanged; only this description was wrong. Recomputing 300 test rows per
> group confirms the convention above matches 300/300 for s5, a5 and m11, while
> the old wording matched 3, 6 and 0 respectively.

## Dataset Generation

The code used to generate this dataset is available at [https://github.com/BeeGass/Group-Dataset-Generator](https://github.com/BeeGass/Group-Dataset-Generator). The repository includes:

- Complete implementation of all permutation groups
- Dataset generation scripts with configurable parameters
- Verification and testing utilities
- Documentation for extending the dataset with additional groups

## Research Applications

This dataset supports various research directions:

1. **Computational Complexity Theory**: Empirical validation of TC⁰/NC¹ separation in neural networks
2. **State-Space Model Analysis**: Testing fundamental limitations of linear recurrent architectures
3. **Transformer Architecture Studies**: Investigating attention mechanism constraints
4. **Mathematical Reasoning**: Benchmarking symbolic manipulation capabilities
5. **Generalization Studies**: Cross-length and cross-group generalization patterns
6. **Representation Learning**: Understanding how models encode algebraic structures

## Citation

When using this dataset in academic work, please cite:

```bibtex
@dataset{gass2024permutation,
  author = {Gass, Bryan},
  title = {Group Theory Collection},
  year = {2024},
  publisher = {Hugging Face},
  url = {https://huggingface.co/datasets/BeeGass/Group-Theory-Collection},
  note = {Organized by computational complexity classes (TC⁰/NC¹)}
}

@software{gass2024generator,
  author = {Gass, Bryan},
  title = {Group Dataset Generator},
  year = {2024},
  url = {https://github.com/BeeGass/Group-Dataset-Generator}
}

@article{merrill2024illusion,
  title = {The Illusion of State in State-Space Models},
  author = {Merrill, William and Jackson, Ashish and Goldstein, Yoav and Weiss, Gail and Angluin, Dana},
  journal = {arXiv preprint arXiv:2404.08819},
  year = {2024}
}
```

## Acknowledgments

This dataset was inspired by the theoretical work of William Merrill and colleagues on "The Illusion of State in State-Space Models" (arXiv:2404.08819), which establishes fundamental computational limitations of state-space models through group-theoretic analysis.

## License

This dataset is released under the MIT License.

## Contact

For questions, issues, or contributions, please use the Hugging Face dataset repository's discussion forum or contact Bryan Gass directly.