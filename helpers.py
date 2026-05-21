def preparar_tiempo(df, columna_timestamp="timestamp"):
    """
    Crea una columna 'tiempo' que comienza en 0 segundos.

    Parameters
    ----------
    df : pandas.DataFrame
        Tabla con los datos del experimento.
    columna_timestamp : str
        Nombre de la columna que contiene el tiempo registrado por Bonsai.

    Returns
    -------
    pandas.DataFrame
        Copia del DataFrame con una nueva columna 'tiempo'.

    Raises
    ------
    KeyError
        Si la columna de timestamp no existe.
    """
    if columna_timestamp not in df.columns:
        raise KeyError(f"No existe la columna '{columna_timestamp}'.")

    df = df.copy()
    df["tiempo"] = df[columna_timestamp] - df[columna_timestamp].min()
    return df


def calcular_hits_totales(hit):
    """
    Calcula la cantidad total de hits.

    Parameters
    ----------
    hit : pandas.Series
        Serie booleana donde True indica que ocurrió un hit.

    Returns
    -------
    int
        Cantidad total de hits.

    Raises
    ------
    ValueError
        Si la serie está vacía.
    """
    if len(hit) == 0:
        raise ValueError("La serie de hits está vacía.")

    return int(hit.sum())


def calcular_hit_rate(hit, tiempo):
    """
    Calcula el hit rate promedio en hits por segundo.

    Parameters
    ----------
    hit : pandas.Series
        Serie booleana donde True indica que ocurrió un hit.
    tiempo : pandas.Series
        Serie con el tiempo relativo en segundos.

    Returns
    -------
    float
        Hits por segundo.

    Raises
    ------
    ValueError
        Si la duración del registro es cero o negativa.
    """
    duracion = tiempo.max() - tiempo.min()

    if duracion <= 0:
        raise ValueError("La duración debe ser mayor a cero.")

    return hit.sum() / duracion


def calcular_tiempo_primer_hit(hit, tiempo):
    """
    Calcula el tiempo en el que ocurrió el primer hit.

    Parameters
    ----------
    hit : pandas.Series
        Serie booleana donde True indica que ocurrió un hit.
    tiempo : pandas.Series
        Serie con el tiempo relativo en segundos.

    Returns
    -------
    float or None
        Tiempo del primer hit. Devuelve None si no hubo hits.

    Raises
    ------
    ValueError
        Si las series tienen distinta longitud.
    """
    if len(hit) != len(tiempo):
        raise ValueError("Las series 'hit' y 'tiempo' deben tener la misma longitud.")

    tiempos_hit = tiempo[hit]

    if len(tiempos_hit) == 0:
        return None

    return float(tiempos_hit.min())


def calcular_tiempo_en_roi(activity_roi, tiempo):
    """
    Calcula cuánto tiempo total estuvo el sujeto dentro del ROI.

    Parameters
    ----------
    activity_roi : pandas.Series
        Serie booleana donde True indica que el sujeto está dentro del ROI.
    tiempo : pandas.Series
        Serie con el tiempo relativo en segundos.

    Returns
    -------
    float
        Tiempo total aproximado dentro del ROI, en segundos.

    Raises
    ------
    ValueError
        Si las series tienen distinta longitud.
    """
    if len(activity_roi) != len(tiempo):
        raise ValueError("Las series 'activity_roi' y 'tiempo' deben tener la misma longitud.")

    dt_promedio = tiempo.diff().median()

    if pd.isna(dt_promedio):
        return 0.0

    return float(activity_roi.sum() * dt_promedio)


def calcular_distancia_recorrida(x, y):
    """
    Calcula la distancia total recorrida en el plano XY.

    Parameters
    ----------
    x : pandas.Series
        Coordenada X.
    y : pandas.Series
        Coordenada Y.

    Returns
    -------
    float
        Distancia total recorrida en unidades de píxeles.

    Raises
    ------
    ValueError
        Si las series tienen distinta longitud.
    """
    if len(x) != len(y):
        raise ValueError("Las series 'x' e 'y' deben tener la misma longitud.")

    dx = x.diff()
    dy = y.diff()

    distancia = np.sqrt(dx**2 + dy**2)

    return float(distancia.sum())


def calcular_distancia_por_hit(x, y, hit):
    """
    Calcula cuánta distancia recorrió el sujeto por cada hit logrado.

    Parameters
    ----------
    x : pandas.Series
        Coordenada X.
    y : pandas.Series
        Coordenada Y.
    hit : pandas.Series
        Serie booleana donde True indica que ocurrió un hit.

    Returns
    -------
    float
        Distancia recorrida por hit.

    Raises
    ------
    ValueError
        Si no hubo hits.
    """
    hits_totales = hit.sum()

    if hits_totales == 0:
        raise ValueError("No se puede calcular distancia por hit porque no hubo hits.")

    distancia_total = calcular_distancia_recorrida(x, y)

    return distancia_total / hits_totales


def calcular_variabilidad_lateral(x):
    """
    Calcula la variabilidad lateral del movimiento.

    Parameters
    ----------
    x : pandas.Series
        Coordenada X del sujeto.

    Returns
    -------
    float
        Desvío estándar de la coordenada X.

    Raises
    ------
    ValueError
        Si la serie está vacía.
    """
    if len(x) == 0:
        raise ValueError("La serie de coordenada X está vacía.")

    return float(x.std())