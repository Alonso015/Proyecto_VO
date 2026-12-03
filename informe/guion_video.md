# Guion del vídeo de AirSpell

**Alonso:** introducción y sistema de seguridad, diapositivas 1 a 9. Unos **3 min 40 s** hablando con calma.
**Miguel:** detección de poses, juego, resultados y cierre, diapositivas 10 a 15. Unos **3 min 45 s**.
**Duración total orientativa:** unos **7 min 25 s**. Los tiempos incluyen las demostraciones indicadas en cada bloque.
Cada bloque indica la diapositiva que va de fondo y lo que conviene enseñar en pantalla.
El texto está pensado para decirlo en voz alta, así que no hace falta leerlo palabra por palabra.

---

## 1. Portada (diapositiva 1) · 15 s

> Hola, somos Alonso Bernabé y Miguel Sobral, y esto es AirSpell, nuestro proyecto de Visión por Ordenador.
> La idea es bastante sencilla: controlar el ordenador solo con la webcam, sin tocar nada.

**En pantalla:** la portada, o tú delante de la cámara saludando.

## 2. Dos niveles (diapositiva 2) · 25 s

> Lo hemos planteado como si fuera un videojuego con dos niveles.
> En el primero, el de seguridad, escribes una contraseña de cuatro letras en el aire con un rotulador verde.
> Si la secuencia es la buena, se desbloquea el segundo nivel. Ahí la cámara ya no busca colores sino tu cuerpo entero, y con cinco poses de brazos juegas a «Semana de finales».
> Todo está hecho con visión clásica, sin redes neuronales, y funciona en tiempo real.

## 3. El mapa del sistema (diapositiva 3) · 20 s

> Este es el esquema general. Antes de nada se calibra la cámara, una sola vez y offline.
> Luego, en cada fotograma, la imagen se corrige, se pone en espejo para que te veas como en un espejo, y según el estado del decodificador va al nivel de seguridad o al juego.

## 4. Calibración (diapositiva 4) · 25 s

> Para calibrar usamos 15 fotos de un damero de 8 por 6 esquinas.
> OpenCV encuentra las esquinas, las afina a nivel subpíxel y con el método de Zhang saca la matriz de la cámara y los coeficientes de distorsión.
> Nos salió un error de 0,88 píxeles, por debajo del píxel, que para una webcam normal está bastante bien.
> Los mapas de corrección se calculan una vez al arrancar, así que en cada fotograma solo hay que aplicarlos y no perdemos FPS.

*(Si Miguel se encarga de la calibración, sáltate este bloque.)*

## 5. Encontrar el rotulador (diapositiva 5) · 30 s

> Vamos con el nivel de seguridad. Lo primero es encontrar el rotulador en cada fotograma.
> Pasamos la imagen a HSV, porque ahí el color va separado del brillo y el verde se aísla mucho mejor que en RGB.
> Con inRange nos quedamos solo con ese verde. Luego limpiamos el ruido con una erosión y dos dilataciones, y del contorno más grande sacamos el centroide con los momentos.
> Ese punto es la punta de nuestro «boli mágico», y es lo que vamos siguiendo.

**En pantalla:** si puedes, enseña un momento la ventana de la máscara mientras mueves el rotulador.

## 6. Del trazo a la letra (diapositiva 6) · 35 s

> Para escribir, pulso la s para empezar el trazo y la e para terminarlo. Mientras tanto se va guardando la posición del rotulador.
> Para reconocer la letra usamos una versión del reconocedor «dólar uno».
> El trazo se suaviza, se remuestrea a 64 puntos para que no importe lo rápido que escribas, se escala y se centra.
> Después se compara con plantillas que hemos grabado nosotros y gana la más parecida, siempre que la distancia baje de 40.
> Al algoritmo original le quitamos la rotación, porque aquí una L girada ya no es una L.
> Tenemos cinco letras, L, V, Z, C y S, elegidas para que se parezcan poco entre ellas.

## 7. En directo (diapositiva 7 + demo) · 30 s

> Así se ve en directo.
> En azul está la letra que ya he escrito, en verde la que estoy dibujando y el punto rojo es el rotulador.
> Arriba aparecen las letras que llevo y abajo la letra reconocida con su distancia. Aquí la Z sale con 14,5, muy lejos del umbral.
> Y todo va a unos 28 FPS, que es lo que marca el contador de arriba.

**En pantalla:** el trozo del vídeo de la demo en el que escribes las letras (en `Video_visión.mp4`, más o menos del minuto 5:20 al 5:45). El guion pide que el FPS se vea en los fotogramas, y en la demo ya sale arriba a la izquierda.

## 8. El decodificador (diapositiva 8) · 30 s

> Cada letra va al decodificador, que guarda hasta cuatro seguidas.
> Cuando llega la cuarta, las compara en orden con la contraseña. Si coinciden, se abre el segundo nivel. Si no, se borra todo y toca empezar de cero.
> La secuencia también se olvida si un trazo no se reconoce o si pasan 20 segundos sin escribir nada.
> Y con la tecla r se reinicia todo y el sistema se vuelve a bloquear.

## 9. Access granted (diapositiva 9) · 10 s

> Y cuando aciertas la contraseña... acceso concedido.
> A partir de aquí os cuenta Miguel el segundo nivel.

**En pantalla:** el momento de la demo en el que sale UNLOCKED y arranca el juego.

---

## Parte de Miguel

## 10. Silueta y esqueleto en estrella (diapositiva 10) · 45 s

> Ahora que estamos dentro, pasamos de seguir el rotulador a detectar el cuerpo.
> Primero salgo del plano y pulso la b para aprender el fondo con MOG2. Después dejamos ese modelo congelado y fijamos la exposición para que la cámara no cambie el brillo automáticamente.
> Al volver, separamos lo que aparece delante del fondo, quitamos las sombras y limpiamos la máscara con apertura y cierre.
> Nos quedamos con el contorno más grande y su caja de seguimiento.
> Desde su centroide buscamos máximos de distancia al contorno: esos extremos nos permiten localizar la cabeza y las manos y formar el esqueleto en estrella.

**En pantalla:** la diapositiva 10, recorriendo de izquierda a derecha las cinco imágenes: fondo, imagen actual, salida de MOG2, silueta limpia y esqueleto. Señala la caja verde y las líneas que unen el centroide con los extremos.

## 11. Cinco poses (diapositiva 11 + demo) · 45 s

> Con ese esqueleto reconocemos las cinco poses que aparecen aquí.
> La I es con los brazos arriba; la T, en cruz; la L, uno arriba y otro de lado; la V, abiertos en diagonal; y la O, cerrados sobre la cabeza.
> Las distinguimos con reglas geométricas sobre la dirección y la longitud de los brazos. Para la O también miramos el hueco sobre la cabeza y la posición de los codos.
> Primero nos colocamos con los brazos abajo para tomar una referencia del tamaño del cuerpo.
> Hay que bajar los brazos antes de lanzar la siguiente pose.

**En pantalla:** primero la diapositiva 11, señalando las poses en el mismo orden del texto. Después, el fragmento de `Video_visión.mp4` de **7:56 a 8:10** que ya usa el montaje: se ve el esqueleto y cómo el personaje copia los movimientos. No hace falta que ese fragmento muestre las cinco poses; sus formas quedan explicadas en la diapositiva.

## 12. Semana de finales (diapositiva 12 + demo) · 50 s

> Estas poses son los mandos de nuestro juego, «Semana de finales».
> Hay seis exámenes, uno por asignatura, y cada enemigo lleva encima la secuencia de poses que hay que hacer para eliminarlo.
> Empezamos cada examen con un diez. Si un enemigo llega hasta el alumno, baja la nota, así que hay que completar las secuencias antes de que nos alcance.
> Los enemigos son guiños a las asignaturas: un PID mal ajustado, un outlier, un mínimo local, un conflicto de merge o un damero.
> También hay ayudas, como el café, que ralentiza a los enemigos durante unos segundos.
> Aquí se ve cómo las letras completadas se ponen verdes mientras el personaje reproduce nuestras poses. Al terminar los seis exámenes aparece el boletín con las notas.

**En pantalla:** la diapositiva 12 y después el fragmento de `Video_visión.mp4` de **8:24 a 8:54**, ya incluido en el montaje. Se ven las secuencias, las poses del jugador, el café y una bajada de nota de 10 a 9 al final. El boletín se menciona como funcionamiento del juego; no aparece en este recorte.

## 13. La puntuación final (diapositiva 13) · 40 s

> Estos son los resultados que recogemos de la calibración y de la demo.
> El error RMS de calibración fue de 0,88 píxeles. En el juego observamos entre 22 y 29 FPS, casi siempre por encima de 25, así que la interacción se mantiene en tiempo real.
> Las letras de la demo dieron distancias entre 9 y 16, frente al umbral de aceptación de 40.
> En las poses, la I, la T y la V entran casi siempre a la primera. La O es la que más cuesta, porque al juntar los brazos cambian los extremos de la silueta.

**En pantalla:** la diapositiva 13. Sigue sus cuatro resultados en este orden: error de calibración arriba a la izquierda, FPS arriba a la derecha, distancias de letras abajo a la izquierda y poses abajo a la derecha. Habla de lo observado en la demo, sin presentarlo como un porcentaje de acierto medido.

## 14. Próximos niveles (diapositiva 14) · 35 s

> A partir de aquí tenemos cuatro mejoras posibles.
> La primera sería añadir Kalman o CamShift para suavizar el seguimiento y mantenerlo cuando falle algún fotograma.
> La segunda, actualizar el fondo poco a poco solo donde no esté la persona, para aguantar mejor los cambios de luz.
> También automatizaríamos el ajuste del color HSV del rotulador, que ahora hacemos a mano.
> Y en el juego podríamos ampliar las poses usando las piernas, añadir un segundo jugador y reconocer más letras en la contraseña.

**En pantalla:** la diapositiva 14, siguiendo los bloques en orden: tracker, fondo, color y juego. Son propuestas de ampliación, no funciones de la versión actual.

## 15. Cierre (diapositiva 15) · 10 s

> Y esto es AirSpell. Tenéis el código, el informe y el vídeo en el repositorio que aparece en pantalla. ¡Muchas gracias!

**En pantalla:** la diapositiva 15, dejando visible el enlace al repositorio hasta que termine la voz.

---

## Consejos para grabar

- Graba la voz por bloques: si te trabas, repites solo ese bloque.
- Deja un segundo de silencio al principio y al final de cada bloque, que luego facilita mucho los cortes.
- Pasa las diapositivas en el modo Presentar para que se vean las animaciones.
- Las diapositivas 1 a 9 son de Alonso y las 10 a 15, de Miguel. Si Miguel graba también la calibración, conserva ese audio como `Diapo_4`.
- Guarda tu voz en `video/voz/`, con un archivo por diapositiva: `Diapo_10`, `Diapo_11`, `Diapo_12`, `Diapo_13`, `Diapo_14` y `Diapo_15` (por ejemplo, `Diapo_10.m4a`).
- Las duraciones son orientativas: el montaje ajusta cada bloque a su audio. En los bloques 11 y 12, la narración acompaña a la diapositiva y al clip; no hay que sumar otra pausa para la demo.
