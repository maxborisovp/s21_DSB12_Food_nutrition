#!/usr/bin/env python3
import sys
from recipes import IngredientsForecast, CheckInput, NutritionFacts, SimilarRecipes, DailyMenuGenerator


def forecast(input_ingr):
    """Прогноз качества рецепта на основе ингредиентов."""
    print("I. OUR FORECAST")
    rating_class = IngredientsForecast(
        input_ingr, "best_final_model_with_features.pkl"
    ).ingredients_predict_rating()

    if rating_class == "great":
        message = f"You might find it tasty, and in our opinion, you are right! The ingredients choice is {rating_class}!"
    else:
        message = f"You might find it tasty, but in our opinion, it is a {rating_class} idea to have a dish with that list of ingredients."

    print(message)


def generate_menu():
    """Генерирует и выводит дневное меню."""
    print("DAILY MENU GENERATION")

    try:
        nutrition = NutritionFacts(csv_path="../datasets/nutrition_facts.csv")
        similar = SimilarRecipes(csv_path="../datasets/similar_recipes.csv")

        menu_generator = DailyMenuGenerator(
            recipes_data=similar.get_recipes_data(),
            nutrition_facts_data=nutrition.get_nutrition_data()
        )

        print("Generating a balanced daily menu...")
        menu = menu_generator.generate_and_print_menu(n_attempts=200)

    except Exception as e:
        print(f"Error generating menu: {e}")


def main(input_ingr):
    forecast(input_ingr)

    print("\nII. NUTRITION FACTS")
    NutritionFacts(input_ingr, "../datasets/nutrition_facts.csv").print_facts()

    print("\nIII. TOP-3 SIMILAR RECIPES:")
    SimilarRecipes(
        input_ingr, "../datasets/similar_recipes.csv").print_recipes()


if __name__ == "__main__":
    try:
        if len(sys.argv) == 1:
            raise ValueError(
                "Invalid number of arguments\n Usage: ./nutritionist.py milk, honey, jam\n or ./nutritionist.py menu"
            )

        if len(sys.argv) == 2 and sys.argv[1].lower() == "menu":
            generate_menu()
            sys.exit(0)

        # на mac
        input_list = [ingr.strip()
                      for ingr in " ".join(sys.argv[1:]).split(", ")]
        input_ingr = CheckInput(input_list).check_input_ingr()
        # на windows
        # input_ingr = CheckInput(sys.argv[1:]).check_input_ingr()
        main(input_ingr)

    except ValueError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")
