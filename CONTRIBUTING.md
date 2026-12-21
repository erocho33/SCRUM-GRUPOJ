# Normas de trabajo con Git

## Ramas

- **`main`**: la versión entregada. Solo se toca al final de cada sprint, pasando lo de `develop`.
- **`develop`**: donde juntamos el trabajo de todos durante el sprint.
- **Ramas de tarea**: para cada cosa nueva, una rama que sale de `develop`. Nombre libre pero que se entienda, por ejemplo `feature/cargar-csv`.

## Cómo trabajamos

1. Antes de empezar, `git pull` en `develop` para tener lo último.
2. Creas tu rama, trabajas y haces commits.
3. Cuando acabas, abres un **Pull Request** hacia `develop`. No se fusiona hasta que lo aprueba otro compañero (lo acordamos en la Retrospective del 21 de diciembre).
4. Los cambios pequeños (una errata, una línea del README...) se pueden hacer directamente en `develop`.
5. En `main` no se toca nada durante el sprint.
6. Si tu rama es de hace tiempo, junta antes lo último de `develop`, y revisa en el Pull Request que no borras código de otro.

## Commits

- Una frase corta que diga qué has hecho: `Añadir .gitignore`, `Leer el CSV con pandas`.
- Si te acuerdas, pon delante el número de la tarea de Taiga: `#13 Añadir .gitignore`.
- Evitar mensajes como "cambios" o "asdf".
