# Ocean Processes and Observation: Saturn's Hexagon

The [pyOM3 code](https://github.com/ceden/pyOM3) is included as a subtree.
That way we can pull the latest changes without creating problems.

## Get the code on marin

Clone the respository to marin:
```
git clone https://github.com/stine-fohrmann/opo-hexagon
```

## Run on marin


1. Navigate to the correct directory
    ```
    cd opo-hexagon
    ```

2. Activate the environment (run after every new login)
    ```
    source source_marin.sh
    ```
3. Run the ACC model
    ```
    python acc1_coarse.py
    ```
    The generated file will be saved in the `data` folder.

## Push to GitHub from marin

1. Setup SSH key as described here: [https://access.redhat.com/kb/6116301](https://access.redhat.com/kb/6116301)
2. Push as normal (preferably to a `dev` branch instead of `main`)
    ```
    git push
    ```

## Update pyOM3

(Should be done occasionally)

To pull the latest pyOM3 code, run

```
git subtree pull --prefix=pyOM3 https://github.com/ceden/pyOM3 main
```