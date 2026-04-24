import random
from collections import defaultdict


def get_target_column(level='subfamily'):
    return 'Family' if level == 'family' else 'Subfamily'


def custom_split_dataset(df, level='subfamily'):
    """
    Implements the original deterministic single-split strategy based on class size.
    """
    print("Starting data splitting process...")
    target_col = get_target_column(level)
    train_indices = []
    test_indices = []

    for _, group in df.groupby(target_col, sort=True):
        indices = group.index.tolist()
        n_samples = len(indices)

        if n_samples == 1:
            train_indices.extend(indices)
            test_indices.extend(indices)
        elif n_samples == 2:
            train_indices.append(indices[0])
            test_indices.append(indices[1])
        else:
            n_train = int(0.8 * n_samples)
            train_indices.extend(indices[:n_train])
            test_indices.extend(indices[n_train:])

    print("Data splitting complete")
    return sorted(train_indices), sorted(test_indices)


def build_deterministic_classwise_folds(df, level='subfamily', n_folds=3):
    """
    Build deterministic classwise folds.

    Rules:
    - n=1: sample appears in both train and test for every fold.
    - n=2: two samples rotate through fold 1 and fold 2 as test samples; fold 3 has no test sample.
    - n>=3: assign class members to folds round-robin in stable input order.
    """
    target_col = get_target_column(level)
    fold_assignments = [dict(train=[], test=[]) for _ in range(n_folds)]

    for _, group in df.groupby(target_col, sort=True):
        indices = group.index.tolist()
        n_samples = len(indices)

        if n_samples == 1:
            idx = indices[0]
            for fold in fold_assignments:
                fold['train'].append(idx)
                fold['test'].append(idx)
            continue

        if n_samples == 2:
            for fold_idx in range(n_folds):
                if fold_idx == 0:
                    fold_assignments[fold_idx]['test'].append(indices[0])
                    fold_assignments[fold_idx]['train'].append(indices[1])
                elif fold_idx == 1:
                    fold_assignments[fold_idx]['test'].append(indices[1])
                    fold_assignments[fold_idx]['train'].append(indices[0])
                else:
                    fold_assignments[fold_idx]['train'].extend(indices)
            continue

        per_fold_test = [[] for _ in range(n_folds)]
        for idx_position, idx in enumerate(indices):
            per_fold_test[idx_position % n_folds].append(idx)

        for fold_idx in range(n_folds):
            test_indices = per_fold_test[fold_idx]
            train_indices = []
            for other_fold_idx in range(n_folds):
                if other_fold_idx != fold_idx:
                    train_indices.extend(per_fold_test[other_fold_idx])

            fold_assignments[fold_idx]['test'].extend(test_indices)
            fold_assignments[fold_idx]['train'].extend(train_indices)

    fold_splits = []
    for fold_idx, fold in enumerate(fold_assignments):
        fold_splits.append({
            'fold_index': fold_idx,
            'train_indices': sorted(fold['train']),
            'test_indices': sorted(fold['test']),
        })

    return fold_splits


def generate_negative_controls(df, test_indices, train_indices, family_to_superfamily_map, level='subfamily'):
    """
    For each class in the test set, generate negative control proteins from other superfamilies.
    """
    print("Generating negative control sets...")
    target_col = get_target_column(level)

    target_to_test_indices = defaultdict(list)
    for idx in test_indices:
        target_class = df.iloc[idx][target_col]
        target_to_test_indices[target_class].append(idx)

    if level == 'subfamily':
        def get_family_prefix(subfamily):
            return '.'.join(subfamily.split('.')[:3])

        subfamily_to_family = {
            subfamily: get_family_prefix(subfamily)
            for subfamily in df['Subfamily'].unique()
        }

        family_superfamily_map = {}
        for subfamily in df['Subfamily'].unique():
            family = subfamily_to_family[subfamily]
            if family in family_to_superfamily_map:
                family_superfamily_map[family] = family_to_superfamily_map[family]
    else:
        subfamily_to_family = None
        family_superfamily_map = family_to_superfamily_map

    print(f"Found {len(family_superfamily_map)} families with superfamily assignments")
    negative_control_indices = {}

    train_index_set = set(train_indices)

    for target_class in sorted(target_to_test_indices):
        class_test_indices = target_to_test_indices[target_class]

        if level == 'subfamily':
            family = subfamily_to_family[target_class]
        else:
            family = target_class

        target_superfamily = family_superfamily_map.get(family)
        n_test = len(class_test_indices)
        n_negative = max(n_test, 5)
        eligible_indices = []

        for idx, row in df.iterrows():
            if idx in train_index_set:
                continue

            other_target_class = row[target_col]
            if other_target_class == target_class:
                continue

            if level == 'subfamily':
                other_family = subfamily_to_family[other_target_class]
            else:
                other_family = other_target_class

            if target_superfamily is None:
                if other_family in family_superfamily_map:
                    eligible_indices.append(idx)
            else:
                other_superfamily = family_superfamily_map.get(other_family)
                if other_superfamily is not None and other_superfamily != target_superfamily:
                    eligible_indices.append(idx)

        if len(eligible_indices) >= n_negative:
            negative_control_indices[target_class] = random.sample(eligible_indices, n_negative)
        else:
            negative_control_indices[target_class] = eligible_indices
            print(
                f"Warning: Not enough negative controls for {target_col.lower()} {target_class}. "
                f"Needed {n_negative}, found {len(eligible_indices)}."
            )

    return negative_control_indices, dict(target_to_test_indices)


def create_validation_with_negatives(
    df,
    train_indices,
    test_indices,
    family_to_superfamily_map,
    level='subfamily',
):
    negative_control_dict, target_to_test_indices = generate_negative_controls(
        df,
        test_indices,
        train_indices,
        family_to_superfamily_map,
        level,
    )

    test_indices_with_negatives = list(test_indices)
    is_negative_control = {idx: False for idx in test_indices}
    target_test_mapping = {}

    for target_class in sorted(target_to_test_indices):
        class_test_indices = target_to_test_indices[target_class]
        negative_indices = negative_control_dict.get(target_class, [])

        for idx in negative_indices:
            if idx not in test_indices_with_negatives:
                test_indices_with_negatives.append(idx)
                is_negative_control[idx] = True

        target_test_mapping[target_class] = {
            'positive': class_test_indices,
            'negative': negative_indices,
        }

    return (
        sorted(train_indices),
        sorted(test_indices_with_negatives),
        is_negative_control,
        target_test_mapping,
    )


def custom_split_dataset_with_negatives(df, family_to_superfamily_map, level='subfamily'):
    """
    Creates the original single train/test split with negative controls.
    """
    print("\n=== Starting Data Preparation Process ===")
    train_indices, test_indices = custom_split_dataset(df, level)
    split_output = create_validation_with_negatives(
        df,
        train_indices,
        test_indices,
        family_to_superfamily_map,
        level,
    )
    print("=== Data Preparation Complete ===\n")
    return split_output


def create_cross_validation_splits_with_negatives(
    df,
    family_to_superfamily_map,
    level='subfamily',
    n_folds=3,
):
    print("\n=== Starting Cross-Validation Data Preparation ===")
    fold_splits = build_deterministic_classwise_folds(df, level=level, n_folds=n_folds)
    prepared_folds = []

    for fold in fold_splits:
        train_indices, val_indices, is_negative_control, target_test_mapping = (
            create_validation_with_negatives(
                df,
                fold['train_indices'],
                fold['test_indices'],
                family_to_superfamily_map,
                level,
            )
        )

        prepared_folds.append({
            'fold_index': fold['fold_index'],
            'train_indices': train_indices,
            'val_indices': val_indices,
            'is_negative_control': is_negative_control,
            'target_test_mapping': target_test_mapping,
        })

    print("=== Cross-Validation Data Preparation Complete ===\n")
    return prepared_folds
